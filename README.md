z## EXNO-3-DS

# AIM:
To read the given data and perform Feature Encoding and Transformation process and save the data to a file.

# ALGORITHM:
STEP 1:Read the given Data.
STEP 2:Clean the Data Set using Data Cleaning Process.
STEP 3:Apply Feature Encoding for the feature in the data set.
STEP 4:Apply Feature Transformation for the feature in the data set.
STEP 5:Save the data to the file.

# FEATURE ENCODING:
1. Ordinal Encoding
An ordinal encoding involves mapping each unique label to an integer value. This type of encoding is really only appropriate if there is a known relationship between the categories. This relationship does exist for some of the variables in our dataset, and ideally, this should be harnessed when preparing the data.
2. Label Encoding
Label encoding is a simple and straight forward approach. This converts each value in a categorical column into a numerical value. Each value in a categorical column is called Label.
3. Binary Encoding
Binary encoding converts a category into binary digits. Each binary digit creates one feature column. If there are n unique categories, then binary encoding results in the only log(base 2)ⁿ features.
4. One Hot Encoding
We use this categorical data encoding technique when the features are nominal(do not have any order). In one hot encoding, for each level of a categorical feature, we create a new variable. Each category is mapped with a binary variable containing either 0 or 1. Here, 0 represents the absence, and 1 represents the presence of that category.

# Methods Used for Data Transformation:
  # 1. FUNCTION TRANSFORMATION
• Log Transformation
• Reciprocal Transformation
• Square Root Transformation
• Square Transformation
  # 2. POWER TRANSFORMATION
• Boxcox method
• Yeojohnson method

# CODING AND OUTPUT:
```
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats

df = pd.read_csv('/content/Encoding Data (1).csv')
df
```
<img width="616" height="527" alt="722989104-4954afb9-753d-444e-8800-f11d32e6d29a" src="https://github.com/user-attachments/assets/df93e03b-9515-405f-ab44-f020402fae34" />


```
from sklearn.preprocessing import OrdinalEncoder

pm = ['Hot', 'Warm', 'Cold']

e1 = OrdinalEncoder(categories=[pm])

e1.fit_transform(df[['ord_2']])
```
<img width="933" height="413" alt="722989819-7105e384-5b71-454f-b819-c6a13fa01d64" src="https://github.com/user-attachments/assets/c29bfb45-e62c-4771-afae-05ae7899cb0a" />

```
df['bo2'] = e1.fit_transform(df[['ord_2']])

df

```
<img width="862" height="548" alt="722990461-038b3019-4735-4a8e-ab28-86aa05ec2eb8" src="https://github.com/user-attachments/assets/7ec73570-bab0-4c9c-9123-5355b1424d1b" />

```
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()

dfc = df.copy()
dfc['ord_2'] = le.fit_transform(dfc['ord_2'])

dfc

```
<img width="1177" height="687" alt="722990909-b6564728-c6be-4fea-90e3-a7bce7502226" src="https://github.com/user-attachments/assets/55b01af5-8eb6-4213-9187-dbaba0b7ede7" />

```
from sklearn.preprocessing import OneHotEncoder

ohe = OneHotEncoder(sparse_output=False)

df2 = df.copy()
enc = pd.DataFrame(ohe.fit_transform(df2[['nom_0']]))

df2 = pd.concat([df2, enc], axis=1)
df2

```

<img width="967" height="690" alt="722991272-143cdf68-022b-4f5b-9ccf-437161a34f58" src="https://github.com/user-attachments/assets/e7bb38c3-a7f7-4916-afc6-13539c89f80d" />

```
df3 = df.copy()

df3 = pd.get_dummies(df3, columns=['nom_0'])

df3
```
<img width="1128" height="595" alt="722991602-c0ebf22e-0ef5-4a25-a2d5-0c2fe8f35f2d" src="https://github.com/user-attachments/assets/dfc2bc47-3dfb-4af5-a24b-c83fdee38f3a" />

```
!pip install --upgrade category_encoders
```
<img width="1312" height="345" alt="722992458-92cd7a1c-cca5-454b-9bf4-8f53ccc32ad4" src="https://github.com/user-attachments/assets/97e95d8a-62fe-48d4-8fcd-9e32e6d93687" />

```
from category_encoders import BinaryEncoder

df = pd.read_csv('/content/data (1).csv')

be = BinaryEncoder()

nd = be.fit_transform(df['Ord_2'])

fb = pd.concat([df, nd], axis=1)

dfb = df.copy()

dfb
```
<img width="858" height="750" alt="722993129-cbe0bead-27d6-465d-b848-71f2229fd073" src="https://github.com/user-attachments/assets/78c1aeda-b711-431e-8f1e-a10f2f745191" />

```
from category_encoders import TargetEncoder

te = TargetEncoder()

cc = df.copy()

new = te.fit_transform(X=cc["City"], y=cc["Target"])

cc = pd.concat([cc, new], axis=1)

cc
```
<img width="987" height="727" alt="722993624-93f89dae-88c7-44c9-a420-32a41f053131" src="https://github.com/user-attachments/assets/4af098e6-e73a-4011-a93d-cbb80a924295" />

```
df = pd.read_csv('/content/Data_to_Transform (1).csv')

df
```
<img width="1213" height="622" alt="722994259-871d1305-58ac-489c-98f2-35b79d2159f9" src="https://github.com/user-attachments/assets/d77baef7-d93d-4534-840f-1cfffde45541" />

```
df.skew()
import numpy as np
np.log(df["Highly Positive Skew"])
np.reciprocal(df["Highly Positive Skew"])

```
<img width="923" height="317" alt="722994874-9e360247-b01e-41a4-9c3f-4e6daa731870" src="https://github.com/user-attachments/assets/ddddf650-8d3c-49c2-88d0-7f899b5485af" />
<img width="818" height="667" alt="722995457-1e6be139-fa70-4ba1-a509-04ad191f1f8b" src="https://github.com/user-attachments/assets/025425f4-3e5d-48dc-9a44-b3b0d194c34f" />
<img width="960" height="618" alt="722995857-0e478076-e8dd-4d34-ba48-411e86a29378" src="https://github.com/user-attachments/assets/78eb53dd-8476-42ff-ba26-2b0dafd41ab5" />

```
from scipy import stats

df["Highly Positive Skew_boxcox"], parameters = stats.boxcox(
    df["Highly Positive Skew"]
)

df.skew()
```
<img width="865" height="495" alt="722997457-9f2b8a86-0e14-403b-982e-c46bc7230a85" src="https://github.com/user-attachments/assets/68fd62f1-0c33-425d-b510-3edaf0320bfc" />

```
df["Moderate Negative Skew_yeojohnson"], parameters = stats.yeojohnson(
    df["Moderate Negative Skew"]
)

df.skew()

```
<img width="1026" height="497" alt="722997867-4b3ed269-b60c-443c-a8d6-4f00a2b9a79a" src="https://github.com/user-attachments/assets/2bb0f84b-028d-4361-80c0-2a61870cf6cb" />

```
df["Highly Negative Skew_yeojohnson"], parameters = stats.yeojohnson(
    df["Highly Negative Skew"]
)

df.skew()
```
<img width="976" height="528" alt="722998268-5c070c5f-c943-4674-8d45-82b575e34503" src="https://github.com/user-attachments/assets/e8a4c742-d97f-46d2-8b8b-4cbc177d8cd6" />

```
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import scipy.stats as stats

sm.qqplot(df["Moderate Negative Skew"],line='45')

plt.show()
```
<img width="577" height="370" alt="723118073-803f3b7c-6e93-44d5-ad7c-f624e2aa9c59" src="https://github.com/user-attachments/assets/44064296-afab-461c-b4c0-ed3985ce5d39" />

```
sm.qqplot(df["Highly Negative Skew_1"], line = '45')
plt.show()
```
<img width="487" height="373" alt="723123569-3c8f6fa3-6356-4917-9322-d051cf6ad485" src="https://github.com/user-attachments/assets/4b872153-5fa1-4d7c-9372-a46fe97698c8" />

## Summary:
In this experiment, we performed feature encoding and feature transformation using Python. We implemented Ordinal, Label, One-Hot, Binary and Target Encoding to convert categorical data into numerical values. We also applied Log, Reciprocal, Square Root, Square, Box-Cox, Yeo-Johnson and Quantile transformations to modify numerical data distributions and reduce skewness. Finally, we used a QQ plot to visualize the distribution.

What I learned: I learned how to preprocess datasets, encode categorical features, transform numerical features and prepare data for machine learning models.
# RESULT:
       # INCLUDE YOUR RESULT HERE

       
