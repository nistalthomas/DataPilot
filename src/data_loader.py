
import csv
from io import BytesIO, StringIO
from pathlib import Path

import pandas as pd


class DataLoadError(Exception):
    """Raised when a dataset cannot be loaded or validated."""


def load_csv(file) -> pd.DataFrame:
    """
    Load and validate a CSV file.

    Accepts a file path or a file-like object.
    Returns a Pandas DataFrame.
    """

    if file is None:
        raise DataLoadError("No file was provided.")

    try:
        if isinstance(file, (str, Path)):
            file_path = Path(file)

            if not file_path.exists():
                raise DataLoadError("The specified file does not exist.")

            if file_path.stat().st_size == 0:
                raise DataLoadError("The uploaded file is empty.")

            content = file_path.read_bytes()

        else:
            if hasattr(file, "seek"):
                file.seek(0)

            content = file.read()

            if isinstance(content, str):
                content = content.encode("utf-8")

            if not isinstance(content, bytes):
                raise DataLoadError("Unsupported file content.")

            if not content:
                raise DataLoadError("The uploaded file is empty.")

        dataframe = None

        for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                decoded_content = content.decode(encoding)

                # Detect the CSV delimiter.
                sample = decoded_content[:8192]
                delimiter = csv.Sniffer().sniff(
                    sample,
                    delimiters=",;\t|"
                ).delimiter

                # Read the original header before Pandas changes it.
                reader = csv.reader(
                    StringIO(decoded_content),
                    delimiter=delimiter
                )

                original_header = next(reader, None)

                if not original_header:
                    raise DataLoadError(
                        "The CSV file does not contain a header."
                    )

                cleaned_header = [
                    column.strip() for column in original_header
                ]

                if any(column == "" for column in cleaned_header):
                    raise DataLoadError(
                        "The CSV file contains an empty column name."
                    )

                if len(cleaned_header) != len(set(cleaned_header)):
                    raise DataLoadError(
                        "The CSV file contains duplicate column names."
                    )

                dataframe = pd.read_csv(
                    BytesIO(content),
                    encoding=encoding,
                    sep=delimiter,
                    skipinitialspace=True
                )

                break

            except UnicodeDecodeError:
                continue

            except csv.Error:
                continue

        if dataframe is None:
            raise DataLoadError(
                "The CSV file could not be parsed. "
                "Check its encoding, delimiter and formatting."
            )

        if dataframe.empty:
            raise DataLoadError(
                "The CSV file contains no data rows."
            )

        if len(dataframe.columns) == 0:
            raise DataLoadError(
                "The CSV file does not contain any columns."
            )

        dataframe.columns = dataframe.columns.astype(str).str.strip()

        return dataframe

    except DataLoadError:
        raise

    except Exception as error:
        raise DataLoadError(
            f"Unable to load the CSV file: {error}"
        ) from error
