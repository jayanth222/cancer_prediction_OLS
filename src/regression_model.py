# import warnings

# warnings.filterwarnings('ignore')
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

from data_preprocessing import split_data


def correlation_among_features(df,cols):
    numeric_cols=df[cols]
    corr=numeric_cols.corr()

    corr_features=set()
    for i in range(len(corr.columns)):
        for j in range(i):
            if abs(corr.iloc[i,j])>0.8:
                colname=corr.columns[i]
                corr_features.add(colname)
    return corr_features


def lr_model(x_train,y_train):
    x_train_with_intercept=sm.add_constant(x_train)
    lr=sm.OLS(y_train,x_train_with_intercept).fit()
    return lr


def identify_significant_vars(lr,p_value_threshold=0.05):
    print(lr.pvalues)
    print(lr.rsquared)
    print(lr.rsquared_adj)
    significant_vars=[var for var in lr.pvalues.keys() if lr.pvalues[var]<p_value_threshold]
    return significant_vars


if __name__=="__main__":
    capped_data=pd.read_excel('data/outliers_capped.xlsx')
    print(capped_data.shape)
    corr_features=correlation_among_features(capped_data,capped_data.columns)
    print(corr_features)

    cols=[col for col in capped_data.columns if col not in corr_features]
    x_train,x_test,y_train,y_test=split_data(capped_data[cols],'TARGET_deathRate')
    lr=lr_model(x_train=x_train,y_train=y_train)
    summary=lr.summary()
    print(summary)

    significant_vars=identify_significant_vars(lr)
    significant_vars.remove("const")
    lr=lr_model(x_train=x_train[significant_vars],y_train=y_train)
    summary=lr.summary()
    print(summary)
    print(lr.pvalues)
    print(lr.rsquared)
    print(lr.rsquared_adj)