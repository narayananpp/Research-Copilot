import pandas as pd
import glob
import os

DATADIR = "/Users/narayanan/PycharmProjects/LLM Experiments/core/data"
parquet_files = glob.glob(f"{DATADIR}/*.parquet")

def load_parquet():
    """
    This function loads the parquet files in a directory and converts them into a single pandas dataframe.
    :return:
    """
    parquet_files = glob.glob(f"{DATADIR}/*.parquet")
    file_list = [pd.read_parquet(f) for f in parquet_files]
    print(file_list)
    df = pd.concat(file_list)

    return df


def load_data_metadata(year=2022):
    """
    This function prepares data and metadata required for ingesting into RAG
    for all years > `year` and only accepted papers.
    """
    df = load_parquet()
    df["text"] = df["title"].fillna('') + "\n" + df["abstract"].fillna('')

    # filter once
    filtered_df = df.loc[
        (df["year"] > year) & (df["decision"].str.contains("accept", case=False, na=False))
    ]

    data = filtered_df["text"].tolist()

    metadata = filtered_df[["id", "decision", "keywords", "labels"]].astype(str).to_dict(orient="records")

    return data, metadata

