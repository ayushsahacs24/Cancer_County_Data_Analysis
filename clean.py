"""
clean.py - Data loading and cleaning for the Cancer County Level project.

The raw dataset stores Population and Median_Household_Income as text
(with commas and a dollar sign). This script converts them to numbers,
adds helper columns (state abbreviation and a county label) and checks
the data quality (missing values and duplicates).

Run directly to produce cleaned_data.csv:
    python clean.py
"""

import pandas as pd

# Raw dataset supplied with the project folder.
RAW = "State_County_FIPS_Code_Population_M.csv"

# State name (spaces removed) -> USPS abbreviation, used for short labels.
ABBR = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR",
    "California": "CA", "Colorado": "CO", "Connecticut": "CT",
    "Delaware": "DE", "DistrictofColumbia": "DC", "Florida": "FL",
    "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL",
    "Indiana": "IN", "Iowa": "IA", "Kansas": "KS", "Kentucky": "KY",
    "Louisiana": "LA", "Maine": "ME", "Maryland": "MD",
    "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN",
    "Mississippi": "MS", "Missouri": "MO", "Montana": "MT",
    "Nebraska": "NE", "Nevada": "NV", "NewHampshire": "NH",
    "NewJersey": "NJ", "NewMexico": "NM", "NewYork": "NY",
    "NorthCarolina": "NC", "NorthDakota": "ND", "Ohio": "OH",
    "Oklahoma": "OK", "Oregon": "OR", "Pennsylvania": "PA",
    "RhodeIsland": "RI", "SouthCarolina": "SC", "SouthDakota": "SD",
    "Tennessee": "TN", "Texas": "TX", "Utah": "UT", "Vermont": "VT",
    "Virginia": "VA", "Washington": "WA", "WestVirginia": "WV",
    "Wisconsin": "WI", "Wyoming": "WY",
}


def load_clean(path=RAW):
    """Load the raw CSV and return (raw, cleaned_df, quality_report).

    FIPS_Code is read as text so leading zeros are preserved.
    """
    raw = pd.read_csv(path, dtype={"FIPS_Code": str})
    df = raw.copy()

    # Correct data types: "6,352" -> 6352 and "$63,800" -> 63800.
    df["Population_n"] = df.Population.str.replace(",", "").astype(float)
    df["Income_n"] = df.Median_Household_Income.str.replace(
        r"[$,]", "", regex=True).astype(float)

    # Helper columns: county names repeat across states, so labels
    # combine the county name with the state abbreviation.
    df["ST"] = df.State.str.replace(" ", "").map(ABBR)
    df["Label"] = df.County.str.replace(r" County$", "", regex=True) \
        + ", " + df.ST

    # Data-quality report: size, missing cells and duplicates.
    rep = dict(rows=len(raw), cols=raw.shape[1],
               missing=int(raw.isnull().sum().sum()),
               dup_rows=int(raw.duplicated().sum()),
               dup_fips=int(raw.FIPS_Code.duplicated().sum()))
    return raw, df, rep


if __name__ == "__main__":
    raw, df, rep = load_clean()
    print("Cleaning summary")
    print("----------------")
    print(f"Rows: {rep['rows']}, Columns: {rep['cols']}")
    print(f"Missing cells: {rep['missing']}")
    print(f"Duplicate rows: {rep['dup_rows']}, "
          f"duplicate FIPS codes: {rep['dup_fips']}")
    print("Converted Population and Median_Household_Income to numbers "
          "(Population_n, Income_n).")
    print("Added helper columns: ST (state abbreviation), "
          "Label (county, state).")

    # Save the cleaned dataset for reuse.
    df.to_csv("cleaned_data.csv", index=False)
    print("Saved cleaned dataset to cleaned_data.csv")
