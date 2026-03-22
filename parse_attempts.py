import os
import pandas as pd
import argparse
from pathlib import Path

def parse_attempt(attempts_path:str) -> pd.DataFrame:
    """
    Loads the attempt path into a  dataframe and returns it

    INPUT PARAMETER
    attempts_path : str

    OUTPUT
    df : pandas dataFrame

    """
    df = pd.read_csv(attempts_path,sep='\t',header=None,names=['doc_path','video_path','label'])
    df["label"] = df["label"].astype(int)
 
    df["doc_subject"]   = df["doc_path"].str.extract(r"(ID\d+)")
    df["doc_index"]     = df["doc_path"].str.extract(r"doc_(\d+)\.")
    df["doc_ext"]       = df["doc_path"].str.extract(r"\.(jpg|png)$")
    df["video_subject"] = df["video_path"].str.extract(r"(ID\d+)")
    df["video_id"]      = df["video_path"].str.extract(r"(video_\d+)$")

    def attack_type(row):
        if row['label']==0:
            return 'bona_fide'
        
        return "same_subject" if row["doc_subject"] == row["video_subject"] else "cross_subject"
    

    df['attack_type'] = df.apply(attack_type,axis=1)

    return df

if __name__=='__main__':
    attempts_path = input("Enter the attempts path path:")

    df = parse_attempt(attempts_path)


    print(f"Total attempts : {len(df)}")
    print(f"Bona fide      : {(df.label == 0).sum()}")
    print(f"Morphed        : {(df.label == 1).sum()}")
    print(f"\nAttack type breakdown:")
    print(df["attack_type"].value_counts().to_string())
    print(f"\nSubjects in doc : {sorted(df.doc_subject.unique())}")
    print(f"Subjects in vid : {sorted(df.video_subject.unique())}")
    print(f"\nSample rows:")
    print(df[["doc_path", "video_path", "label", "attack_type"]].head(6).to_string(index=False))
