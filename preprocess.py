import pandas as pd
def load_data():
    df = pd.read_excel(
        "data/Forecasting Case- Study.xlsx"
    )
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["State", "Date"])
    all_states = []

    for state in df["State"].unique():
        temp = df[df["State"] == state].copy()

        temp = temp.set_index("Date")

        temp = temp.asfreq("D")

        temp["State"] = state

        temp["Total"] = temp["Total"].interpolate()

        temp = temp.reset_index()

        all_states.append(temp)

    df = pd.concat(all_states)
    return df
def create_features(df):
    df["lag_1"] = (
        df.groupby("State")["Total"].shift(1)
    )
    df["lag_7"] = (
        df.groupby("State")["Total"].shift(7)
    )
    df["rolling_mean_7"] = (
        df.groupby("State")["Total"]
        .transform(lambda x: x.rolling(7).mean())
    )
    df["day_of_week"] = (
        df["Date"].dt.dayofweek
    )
    df["month"] = (
        df["Date"].dt.month
    )
    df = df.dropna()
    return df