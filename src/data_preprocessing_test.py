from src.data_injest import DataInjestion
from src.data_preprocessing import find_constant_columns,find_columns_with_few_values,drop_or_fill
from src.feature_engineering import bin_to_num,cat_to_col,one_hot_encoding

injest_data=DataInjestion('./data/cancer_reg.xlsx')
df=injest_data.load_data()

constant_columns=find_constant_columns(dataframe=df)
print(constant_columns)

columnns_with_few_unique_values=find_columns_with_few_values(df,10)
print(columnns_with_few_unique_values)

df=bin_to_num(dataframe=df)
df=cat_to_col(data=df)
df=one_hot_encoding(data=df)

df=drop_or_fill(df)

df.to_csv('data/processed_data.csv')