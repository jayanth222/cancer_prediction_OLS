import pandas as pd
from sklearn.preprocessing import OneHotEncoder

def bin_to_num(dataframe:pd.DataFrame):
    binnedIncMeidan=[]
    for i in dataframe['binnedInc']:
        i=[float(x) for x in i.strip("()[]").split(',')]
        binnedIncMeidan.append((i[0]+i[1])/2)
    dataframe['binnedIncMedian']=binnedIncMeidan
    dataframe.drop(columns='binnedInc',inplace=True)
    return dataframe


def cat_to_col(data:pd.DataFrame):
    counties=[]
    states=[]
    for i in data['Geography']:
        [county,state]=i.split(',')
        counties.append(county)
        states.append(state)
    data['county'],data['state']=counties,states
    data.drop(columns='Geography',inplace=True)
    return data


def one_hot_encoding(data:pd.DataFrame):
    categorical_columns=data.select_dtypes(include=['object']).columns.to_list()
    if not categorical_columns:
        return data
    one_hot_encoder=OneHotEncoder(sparse_output=False,handle_unknown='ignore')
    one_hot_encoded=one_hot_encoder.fit_transform(data[categorical_columns])
    one_hot_df=pd.DataFrame(one_hot_encoded,columns=one_hot_encoder.get_feature_names_out(categorical_columns),index=data.index)
    data.drop(columns=categorical_columns,inplace=True)
    data=pd.concat([data,one_hot_df],axis=1)
    return data