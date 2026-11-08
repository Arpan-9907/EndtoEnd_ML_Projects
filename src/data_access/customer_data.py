import sys
from typing import Optional

import numpy as np
import pandas as pd

from src.configuration.mongo_db_connection import MongoDBClient
from src.constant.database import DATABASE_NAME
from src.exception import CustomerException


class CustomerData:
    """
    This class help to export entire mongo db record as pandas dataframe
    """

    def __init__(self):
        """
        """
        try:
            self.mongo_client = MongoDBClient(database_name=DATABASE_NAME)
        except Exception as e:
            raise CustomerException(e, sys)

    def export_collection_as_dataframe(
        self, collection_name: str, database_name: Optional[str] = None
    ) -> pd.DataFrame:
        try:
            """
            export entire collectin as dataframe:
            return pd.DataFrame of collection
            """
            if database_name is None:
                collection = self.mongo_client.database[collection_name]
                if collection.count_documents({}) == 0 and "Customer_Categoriger" in self.mongo_client.database.list_collection_names():
                    collection = self.mongo_client.database["Customer_Categoriger"]
            else:
                collection = self.mongo_client[database_name][collection_name]
                if collection.count_documents({}) == 0 and "Customer_Categoriger" in self.mongo_client[database_name].list_collection_names():
                    collection = self.mongo_client[database_name]["Customer_Categoriger"]
            df = pd.DataFrame(list(collection.find()))
            if "_id" in df.columns.to_list():
                df = df.drop(columns=["_id"])
            df.replace({"na": np.nan}, inplace=True)
            return df
        except Exception as e:
            raise CustomerException(e, sys)
