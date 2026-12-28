"""Score an offline CSV of URLs OR HDFS event traces. Preserves input fields."""
from pathlib import Path
import argparse
import csv
import torch
from src.common import encode, read_json, score
from src.urls import URLCNN
from src.logs import LogGRU, parse_events

ROOT = Path(__file__).resolve().parent

def load_detector(field, model_dir):
    if field == "url":
        config = read_json(model_dir/"url.json")
        model = URLCNN(len(config["vocab"])+2, kernel=config["kernel"])
        path = model_dir/"cnn.pt"
    else:
        config = read_json(model_dir/"log.json")
        model = LogGRU(len(config["vocab"])+2, hidden=config["hidden"])
        path = model_dir/"gru.pt"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval(), config

def predict(source, target, model_dir=ROOT/"models"):
    source, target = Path(source), Path(target)
    if source.resolve()==target.resolve():
        raise ValueError("Choose a separate output path to preserve the input.")
    with source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        fields = [k for k in ("url","events") if k in columns]
        if len(fields)!=1 or len(set(columns))!=len(columns) or {"score","alert"} & set(columns):
            raise ValueError("Use unique headers and exactly one of url or events. Reserve score and alert for output.")
        field = fields[0]
        rows = list(reader)
    model, cfg = load_detector(field, Path(model_dir))
    threshold = cfg["threshold"]
    torch.set_num_threads(2)
    for start in range(0,len(rows),1024):
        group = rows[start:start+1024]
        inputs = []
        for i, row in enumerate(group,start+2):
            if None in row or None in row.values() or not row[field].strip():
                raise ValueError(f"Check CSV columns or missing data on row {i}")
            try:
                inputs.append(parse_events(row[field]) if field=="events" else row[field])
            except ValueError as exc:
                raise ValueError(f"Row {i} - {exc}") from exc
        data = encode(inputs,cfg["vocab"],cfg["length"])
        for row, prob in zip(group,score(model,data)):
            row["score"] = format(float(prob),".10g")
            row["alert"] = int(float(prob)>=threshold)
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open("w",encoding="utf8",newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns+["score","alert"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"{field} | {len(rows)} rows | cutoff {threshold:.7f} | {target.name}")

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--models",type=Path,default=ROOT/"models")
    args=parser.parse_args()
    predict(args.input,args.output,args.models)

