# Data

`Mental_Health_Dataset.csv` is the student depression survey file used in the paper (27,855 rows after the authors'
cleaning; columns: id, Gender, Age, Academic Pressure, CGPA, Study Satisfaction, Sleep Duration, Dietary Habits,
Degree, "Have you ever had suicidal thoughts ?", Study Hours, Financial Stress, Family History of Mental Illness,
Depression).

It originates from the public Kaggle "Student Depression Dataset" (see references [14] and [15] of the paper).
Records appear to be synthetic and the definition of the `Depression` label is not documented (see the paper,
Section 3.1 and Section 5.3). No real person can be identified from this file.

`src/common.py` can also read the raw Kaggle file (quoted text values, Yes/No answers, `Profession` column):
set the environment variable `DATA_PATH=/path/to/raw.csv`.
