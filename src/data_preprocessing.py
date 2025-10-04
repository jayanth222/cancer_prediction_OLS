import pandas as pd
from sklearn.model_selection import train_test_split

def find_constant_columns(dataframe:pd.DataFrame)->list[str]:
    constant_columns=[]
    for column in dataframe.columns:
        unique_values=dataframe[column].unique()
        if len(unique_values)==1:
            constant_columns.append(column)
    return constant_columns


def delete_constant_columns(dataframe:pd.DataFrame,columns_to_delete:list[str])->pd.DataFrame:
    dataframe=dataframe.drop(columns=columns_to_delete,axis=1)
    return dataframe


def find_columns_with_few_values(dataframe:pd.DataFrame,threshold:int):
    constant_columns=[]
    for column in dataframe.columns:
        unique_values=dataframe[column].unique()
        if len(unique_values)<threshold:
            constant_columns.append(column)
    return constant_columns


def find_duplicated_rows(dataframe:pd.DataFrame):
    return dataframe[dataframe.duplicated()]


def delete_duplicated_rows(dataframe:pd.DataFrame):
    return dataframe.drop_duplicates(ignore_index=True)


def drop_or_fill(data:pd.DataFrame):
    cols_to_del=data.columns[data.isna().mean()>0.5]
    data.drop(columns=cols_to_del,inplace=True)
    data.fillna(data.mean(),inplace=True)
    return data


def split_data(data:pd.DataFrame,target):
    X_train,X_test,y_train,y_test=train_test_split(data.drop(columns=[target]),data[target],test_size=0.3,random_state=42)
    return X_train,X_test,y_train,y_test