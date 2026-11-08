from src.cloud_storage.aws_storage import SimpleStorageService
from src.exception import CustomerException
from src.ml.model.estimator import CustomerSegmentationModel
import sys
from pandas import DataFrame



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


class CustomerClusterEstimator:
    """
    This class is used to save and retrieve src model in s3 bucket and to do prediction
    """

    def __init__(self,bucket_name,model_path,):
        """
        :param bucket_name: Name of your model bucket
        :param model_path: Location of your model in bucket
        """
        self.bucket_name = bucket_name
        self.s3 = SimpleStorageService()
        self.model_path = model_path
        self.loaded_model:CustomerSegmentationModel=None


    def is_model_present(self,model_path):
        try:
            return self.s3.s3_key_path_available(bucket_name=self.bucket_name, s3_key=model_path)
        except Exception as e:
            print(e)
            return False

    def load_model(self,)->CustomerSegmentationModel:
        """
        Load the model from the model_path
        :return:
        """
        model = self.s3.load_model(self.model_path,bucket_name=self.bucket_name)
        if hasattr(model, "preprocessing_object"):
            sanitize_preprocessor(model.preprocessing_object)
        return model

    def save_model(self,from_file,remove:bool=False)->None:
        """
        Save the model to the model_path
        :param from_file: Your local system model path
        :param remove: By default it is false that mean you will have your model locally available in your system folder
        :return:
        """
        
        try:
            self.s3.upload_file(from_file,
                                to_filename=self.model_path,
                                bucket_name=self.bucket_name,
                                remove=remove
                                )
        except Exception as e:
            raise (e, sys)


    def predict(self,dataframe:DataFrame):
        """
        :param dataframe:
        :return:
        """
        try:
            if self.loaded_model is None:
                self.loaded_model = self.load_model()
            if hasattr(self.loaded_model, "preprocessing_object"):
                sanitize_preprocessor(self.loaded_model.preprocessing_object)
            return self.loaded_model.predict(dataframe)
        except Exception as e:
            raise CustomerException(e,sys)