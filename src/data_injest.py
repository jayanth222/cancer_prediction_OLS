import pandas as pd

class DataInjestion:
    def __init__(self,file_path):
        self.file_path=file_path
    def load_data(self)->pd.DataFrame:
        data=pd.read_excel(self.file_path)
        return data