
from io import BytesIO

import pandas as pd
import pytest

from src.data_loader import load_csv, DataLoadError


def test_load_valid_csv():
    csv_content = (
        b"Name,Age,Marks\n"
        b"Akhil,22,85\n"
        b"Anjali,23,92\n"
    )

    dataframe = load_csv(BytesIO(csv_content))

    assert isinstance(dataframe, pd.DataFrame)
    assert dataframe.shape == (2, 3)
    assert dataframe.columns.tolist() == ["Name", "Age", "Marks"]


def test_load_empty_file():
    with pytest.raises(DataLoadError):
        load_csv(BytesIO(b""))


def test_load_file_with_no_data_rows():
    csv_content = b"Name,Age,Marks\n"

    with pytest.raises(DataLoadError):
        load_csv(BytesIO(csv_content))


def test_load_duplicate_column_names():
    csv_content = b"Name,Age,Age\nAkhil,22,85\n"

    with pytest.raises(DataLoadError):
        load_csv(BytesIO(csv_content))


def test_load_nonexistent_file():
    with pytest.raises(DataLoadError):
        load_csv("sample_data/nonexistent.csv")


def test_load_csv_with_whitespace_in_column_names():
    csv_content = b" Name , Age , Marks \nAkhil,22,85\n"

    dataframe = load_csv(BytesIO(csv_content))

    assert dataframe.columns.tolist() == ["Name", "Age", "Marks"]
