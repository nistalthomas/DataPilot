
from typing import Any

import pandas as pd

from src.data_profiler import profile_dataframe
from src.analysis.descriptive_stats import calculate_descriptive_statistics
from src.analysis.groupby_analysis import groupby_analysis, top_n_analysis
from src.analysis.correlation import calculate_correlation
from src.analysis.outlier_detection import detect_outliers
from src.analysis.hypothesis_testing import perform_hypothesis_test


# --------------------------------------------------
# 1. Missing Values Handler
# --------------------------------------------------

def get_missing_values(
    dataframe: pd.DataFrame,
    column: str = None
) -> dict:
    """
    Return missing-value counts and percentages
    for the entire dataset or a selected column.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if dataframe.empty:
        raise ValueError("The dataset is empty.")

    if column is not None and column not in dataframe.columns:
        raise ValueError(f"Column '{column}' does not exist.")

    # Handle a specific column
    if column is not None:
        missing_count = int(dataframe[column].isna().sum())

        return {
            "column": column,
            "missing_count": missing_count,
            "missing_percentage": float(
                round((missing_count / len(dataframe)) * 100, 2)
            ),
            "total_rows": len(dataframe)
        }

    # Handle the entire dataset
    missing_counts = dataframe.isna().sum()

    missing_summary = {
        col: {
            "missing_count": int(missing_counts[col]),
            "missing_percentage": float(
                round((missing_counts[col] / len(dataframe)) * 100, 2)
            )
        }
        for col in dataframe.columns
    }

    return {
        "total_rows": len(dataframe),
        "missing_summary": missing_summary,
        "total_missing_values": int(missing_counts.sum())
    }


# --------------------------------------------------
# 2. Approved Tool Schemas
# --------------------------------------------------

TOOL_SCHEMAS = {

    "dataset_summary": {
        "description": "Get an overview of the uploaded dataset, including dimensions, column names, data types and profile.",
        "parameters": {
            "type": "object",
            "properties": {},
            "required": []
        }
    },

    "missing_values": {
        "description": "Identify missing values and their percentages in the dataset, optionally for a specific column.",
        "parameters": {
            "type": "object",
            "properties": {
                "column": {
                    "type": "string",
                    "description": "Optional column name to inspect."
                }
            },
            "required": []
        }
    },

    "groupby_analysis": {
        "description": "Group the dataset by a categorical column and calculate an aggregation on a selected column.",
        "parameters": {
            "type": "object",
            "properties": {
                "group_column": {
                    "type": "string",
                    "description": "Column used to create groups."
                },
                "value_column": {
                    "type": "string",
                    "description": "Column on which the aggregation is performed."
                },
                "aggregation": {
                    "type": "string",
                    "enum": ["sum", "mean", "median", "count", "min", "max"],
                    "description": "Aggregation method."
                }
            },
            "required": ["group_column", "value_column", "aggregation"]
        }
    },

    "top_n_analysis": {
        "description": "Find the top N categories or records based on a selected column or metric.",
        "parameters": {
            "type": "object",
            "properties": {
                "column": {
                    "type": "string",
                    "description": "Column used for ranking."
                },
                "n": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "description": "Number of top results."
                },
                "metric_column": {
                    "type": "string",
                    "description": "Optional numeric column used to calculate ranking."
                },
                "aggregation": {
                    "type": "string",
                    "enum": ["sum", "mean", "median", "count", "min", "max"],
                    "description": "Aggregation used for ranking."
                }
            },
            "required": ["column", "n"]
        }
    },

    "correlation_analysis": {
        "description": "Calculate relationships between numerical columns using Pearson or Spearman correlation.",
        "parameters": {
            "type": "object",
            "properties": {
                "method": {
                    "type": "string",
                    "enum": ["pearson", "spearman"],
                    "description": "Correlation method."
                },
                "columns": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of numerical columns to analyse."
                }
            },
            "required": ["method"]
        }
    },

    "outlier_detection": {
        "description": "Identify unusual observations in a numerical column using the IQR or Z-score method.",
        "parameters": {
            "type": "object",
            "properties": {
                "column": {
                    "type": "string",
                    "description": "Numerical column to inspect."
                },
                "method": {
                    "type": "string",
                    "enum": ["iqr", "zscore"],
                    "description": "Outlier detection method."
                }
            },
            "required": ["column", "method"]
        }
    },

    "statistical_test": {
        "description": "Perform a t-test, chi-square test or ANOVA on suitable dataset columns.",
        "parameters": {
            "type": "object",
            "properties": {
                "test_type": {
                    "type": "string",
                    "enum": ["t_test", "chi_square", "anova"],
                    "description": "Statistical test to perform."
                },
                "target": {
                    "type": "string",
                    "description": "Target column for the statistical test."
                },
                "group_column": {
                    "type": "string",
                    "description": "Optional grouping column for t-test or ANOVA."
                },
                "feature_column": {
                    "type": "string",
                    "description": "Optional second categorical column for chi-square."
                },
                "alpha": {
                    "type": "number",
                    "minimum": 0,
                    "maximum": 1,
                    "description": "Significance level. Defaults to 0.05."
                }
            },
            "required": ["test_type", "target"]
        }
    }
}


# --------------------------------------------------
# 3. Mapping Tool Names to Python Functions
# --------------------------------------------------

TOOL_FUNCTIONS = {
    "dataset_summary": profile_dataframe,
    "missing_values": get_missing_values,
    "groupby_analysis": groupby_analysis,
    "top_n_analysis": top_n_analysis,
    "correlation_analysis": calculate_correlation,
    "outlier_detection": detect_outliers,
    "statistical_test": perform_hypothesis_test,
}



# --------------------------------------------------
# 4. Tool Argument Validation
# --------------------------------------------------

def validate_tool_arguments(
    tool_name: str,
    arguments: dict
) -> dict:
    """
    Validate a requested tool name and its arguments
    against the approved tool schemas.
    """

    # Check whether the requested tool exists
    if tool_name not in TOOL_SCHEMAS:
        raise ValueError(f"Unknown tool: '{tool_name}'.")

    # Arguments must be provided as a dictionary
    if not isinstance(arguments, dict):
        raise TypeError("Tool arguments must be a dictionary.")

    schema = TOOL_SCHEMAS[tool_name]["parameters"]
    properties = schema["properties"]
    required = schema["required"]

    # Check for missing required arguments
    missing_arguments = [
        arg for arg in required if arg not in arguments
    ]

    if missing_arguments:
        raise ValueError(
            f"Missing required arguments: {missing_arguments}"
        )

    # Reject arguments that are not approved
    unexpected_arguments = [
        arg for arg in arguments if arg not in properties
    ]

    if unexpected_arguments:
        raise ValueError(
            f"Unexpected arguments: {unexpected_arguments}"
        )

    # Validate each supplied argument
    for arg_name, value in arguments.items():

        definition = properties[arg_name]
        expected_type = definition["type"]

        # String validation
        if expected_type == "string":
            if not isinstance(value, str) or not value.strip():
                raise TypeError(
                    f"Argument '{arg_name}' must be a non-empty string."
                )

        # Integer validation (booleans are not accepted)
        elif expected_type == "integer":
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"Argument '{arg_name}' must be an integer."
                )

        # Number validation
        elif expected_type == "number":
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
            ):
                raise TypeError(
                    f"Argument '{arg_name}' must be a number."
                )

        # Array validation
        elif expected_type == "array":
            if not isinstance(value, list):
                raise TypeError(
                    f"Argument '{arg_name}' must be a list."
                )

            if not all(
                isinstance(item, str) and item.strip()
                for item in value
            ):
                raise TypeError(
                    f"All items in '{arg_name}' must be non-empty strings."
                )

        # Enum validation
        allowed_values = definition.get("enum")

        if allowed_values is not None and value not in allowed_values:
            raise ValueError(
                f"Invalid value '{value}' for '{arg_name}'. "
                f"Allowed values: {allowed_values}"
            )

        # Minimum and maximum validation
        if "minimum" in definition:
            if value < definition["minimum"]:
                raise ValueError(
                    f"Argument '{arg_name}' must be at least "
                    f"{definition['minimum']}."
                )

        if "maximum" in definition:
            if value > definition["maximum"]:
                raise ValueError(
                    f"Argument '{arg_name}' must not exceed "
                    f"{definition['maximum']}."
                )

    return arguments



# --------------------------------------------------
# 5. Execute Approved Tools
# --------------------------------------------------

def execute_tool(
    dataframe: pd.DataFrame,
    tool_name: str,
    arguments: dict
) -> dict:
    """
    Validate and execute an approved analytical tool.

    Returns a structured result containing either
    the analysis output or an error message.
    """

    try:
        # Validate the dataset
        if not isinstance(dataframe, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        if dataframe.empty:
            raise ValueError("The dataset is empty.")

        # Validate tool name and arguments
        validated_arguments = validate_tool_arguments(
            tool_name,
            arguments
        )

        # Retrieve the approved Python function
        tool_function = TOOL_FUNCTIONS[tool_name]

        # Execute the function
        result = tool_function(
            dataframe,
            **validated_arguments
        )

        return {
            "success": True,
            "tool_name": tool_name,
            "result": result
        }

    except (ValueError, TypeError, KeyError) as error:
        return {
            "success": False,
            "tool_name": tool_name,
            "error": str(error)
        }

    except Exception:
        return {
            "success": False,
            "tool_name": tool_name,
            "error": "The requested analysis could not be completed."
        }
