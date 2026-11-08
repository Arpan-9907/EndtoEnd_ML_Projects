from pandas import DataFrame
from sklearn.pipeline import Pipeline
from src.exception import CustomerException
from src.logger import logging
import os, sys

from dataclasses import dataclass




import numpy as np


def sanitize_preprocessor(preprocessor):
    """
    Ensure all SimpleImputers inside a preprocessor ColumnTransformer/Pipeline
    have float64 _fill_dtype and float64 statistics_ rather than dtype('O'),
    preventing scikit-learn 'The dtype of the filling value cannot be cast' errors.
    """
    if preprocessor is None:
        return
    try:
        def _fix_imputer(step):
            if hasattr(step, "_fill_dtype"):
                if getattr(step, "_fill_dtype", None) in (np.dtype("O"), object, None, np.dtype("int64"), int):
                    step._fill_dtype = np.dtype("float64")
            if hasattr(step, "statistics_") and step.statistics_ is not None:
                if getattr(step.statistics_, "dtype", None) != np.float64:
                    try:
                        step.statistics_ = np.asarray(step.statistics_, dtype=np.float64)
                    except Exception:
                        pass
            if hasattr(step, "fill_value") and (step.fill_value is None or isinstance(step.fill_value, str)):
                try:
                    step.fill_value = float(step.fill_value)
                except Exception:
                    step.fill_value = 0.0

        if hasattr(preprocessor, "transformers_"):
            for _, trans, _ in preprocessor.transformers_:
                if hasattr(trans, "named_steps"):
                    for _, step in trans.named_steps.items():
                        _fix_imputer(step)
                elif hasattr(trans, "steps"):
                    for _, step in trans.steps:
                        _fix_imputer(step)
                else:
                    _fix_imputer(trans)
        elif hasattr(preprocessor, "named_steps"):
            for _, step in preprocessor.named_steps.items():
                _fix_imputer(step)
        elif hasattr(preprocessor, "steps"):
            for _, step in preprocessor.steps:
                _fix_imputer(step)
        else:
            _fix_imputer(preprocessor)
    except Exception:
        pass


class CustomerSegmentationModel:
    def __init__(self, preprocessing_object: Pipeline, trained_model_object: object):
        self.preprocessing_object = preprocessing_object
        self.trained_model_object = trained_model_object

    def predict(self, dataframe: DataFrame) -> DataFrame:
        logging.info("Entered predict method of srcTruckModel class")

        try:
            logging.info("Using the trained model to get predictions")

            sanitize_preprocessor(self.preprocessing_object)
            transformed_feature = self.preprocessing_object.transform(dataframe)

            logging.info("Used the trained model to get predictions")
            return self.trained_model_object.predict(transformed_feature)

        except Exception as e:
            raise CustomerException(e, sys) from e

    def __repr__(self):
        return f"{type(self.trained_model_object).__name__}()"

    def __str__(self):
        return f"{type(self.trained_model_object).__name__}()"
