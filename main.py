import os
import json
import argparse
import sys
from tqdm import tqdm
from copy import copy
import logging
from data import StrategyQA, WikiMultiHopQA, HotpotQA, IIRC, BIOASQ, PubmedQA, NaturalQuestions, PopQA, TriviaQA, WebQuestions
from generate import *

logging.basicConfig(level=logging.INFO) 
logger = logging.getLogger(__name__)


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config_path", type=str, required=True)
    parser.add_argument(
        "--rs",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable or disable retrieval suppression, overriding the configuration.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the newest numeric run directory under output_dir.",
    )
    parser.add_argument(
        "--resume_dir",
        type=str,
        default=None,
        help="Resume from a specific existing run directory containing output.txt.",
    )
    cli_args = parser.parse_args()
    config_path = cli_args.config_path
    if not os.path.isabs(config_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        candidates = [
            os.path.join(script_dir, "config", config_path, "config.json"),
            os.path.join(os.path.dirname(script_dir), "config", config_path, "config.json"),
        ]
        config_path = next((path for path in candidates if os.path.exists(path)), candidates[0])
    with open(config_path, "r") as f:
        args = json.load(f)
    args = argparse.Namespace(**args)
    if cli_args.rs is not None:
        args.retrieval_suppression = cli_args.rs
    else:
        args.retrieval_suppression = getattr(args, "retrieval_suppression", False)
        if not isinstance(args.retrieval_suppression, bool):
            parser.error("retrieval_suppression must be a JSON boolean.")
    args.config_path = config_path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    for path_key in ("model_name_or_path", "data_path", "output_dir"):
        value = getattr(args, path_key, None)
        if value and not os.path.isabs(value):
            setattr(args, path_key, os.path.abspath(os.path.join(script_dir, value)))
    args.resume = cli_args.resume
    args.resume_dir = cli_args.resume_dir
    if args.resume_dir and not os.path.isabs(args.resume_dir):
        args.resume_dir = os.path.abspath(os.path.join(script_dir, args.resume_dir))
    if "shuffle" not in args:
        args.shuffle = False
    if "use_counter" not in args:
        args.use_counter = True
    return args


def _next_output_dir(output_dir):
    if os.path.exists(output_dir) is False:
        os.makedirs(output_dir)
    dir_name = os.listdir(output_dir)
    for i in range(10000):
        if str(i) not in dir_name:
            path = os.path.join(output_dir, str(i))
            os.makedirs(path)
            return path
    raise RuntimeError(f"Could not create a numeric output directory under {output_dir}")


def _latest_output_dir(output_dir):
    if os.path.exists(output_dir) is False:
        raise FileNotFoundError(f"Cannot resume because output_dir does not exist: {output_dir}")
    numeric_dirs = [
        name for name in os.listdir(output_dir)
        if name.isdigit() and os.path.isdir(os.path.join(output_dir, name))
    ]
    if not numeric_dirs:
        raise FileNotFoundError(f"Cannot resume because no numeric run directory exists under {output_dir}")
    return os.path.join(output_dir, str(max(int(name) for name in numeric_dirs)))


def _load_completed_qids(output_path):
    completed_qids = set()
    valid_lines = []
    dropped_lines = 0
    if not os.path.exists(output_path):
        return completed_qids

    with open(output_path, "r", encoding="utf-8") as fin:
        for line_no, line in enumerate(fin, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                dropped_lines += 1
                logger.warning(f"Dropping invalid JSON line while resuming: {output_path}:{line_no}")
                continue
            qid = record.get("qid")
            if qid is None:
                dropped_lines += 1
                logger.warning(f"Dropping line without qid while resuming: {output_path}:{line_no}")
                continue
            completed_qids.add(qid)
            valid_lines.append(json.dumps(record, ensure_ascii=False) + "\n")

    if dropped_lines:
        with open(output_path, "w", encoding="utf-8") as fout:
            fout.writelines(valid_lines)
        logger.warning(f"Rewrote {output_path} after dropping {dropped_lines} invalid line(s).")

    return completed_qids


def main():
    args = get_args()
    logger.info(f"{args}")

    if args.resume_dir:
        args.output_dir = args.resume_dir
        if os.path.exists(args.output_dir) is False:
            raise FileNotFoundError(f"Cannot resume because resume_dir does not exist: {args.output_dir}")
    elif args.resume:
        args.output_dir = _latest_output_dir(args.output_dir)
    else:
        args.output_dir = _next_output_dir(args.output_dir)
    logger.info(f"output dir: {args.output_dir}")
    saved_config = os.path.join(args.output_dir, "config.json")
    if (args.resume or args.resume_dir) and os.path.isfile(saved_config):
        with open(saved_config, "r") as f:
            saved_rs = json.load(f).get("retrieval_suppression", False)
        if saved_rs != args.retrieval_suppression:
            raise ValueError("Cannot change retrieval suppression when resuming. Start a new run to switch modes.")
    with open(saved_config, "w") as f:
        json.dump(args.__dict__, f, indent=4)

    output_path = os.path.join(args.output_dir, "output.txt")
    completed_qids = _load_completed_qids(output_path) if (args.resume or args.resume_dir) else set()
    if completed_qids:
        logger.info(f"resume enabled: loaded {len(completed_qids)} completed qid(s) from {output_path}")
    output_file = open(output_path, "a" if (args.resume or args.resume_dir) else "w", encoding="utf-8")

    # load data
    if args.dataset == "strategyqa":
        data = StrategyQA(args.data_path)
    elif args.dataset == "2wikimultihopqa":
        data = WikiMultiHopQA(args.data_path)
    elif args.dataset == "hotpotqa":
        data = HotpotQA(args.data_path)
    elif args.dataset == "iirc":
        data = IIRC(args.data_path)
    elif args.dataset == "bioasq_7b_yesno":
        data = BIOASQ(args.data_path)
    elif args.dataset == "pubmedQA":
        data = PubmedQA(args.data_path)
    elif args.dataset == "nq":
        data = NaturalQuestions(args.data_path)
    elif args.dataset == "popqa":
        data = PopQA(args.data_path)
    elif args.dataset == "triviaqa":
        data = TriviaQA(args.data_path)
    elif args.dataset == "web_questions":
        data = WebQuestions(args.data_path)
    else:
        raise NotImplementedError
    data.format(fewshot=args.fewshot)
    data = data.dataset
    if args.shuffle:
        data = data.shuffle()
    if args.sample != -1:
        samples = min(len(data), args.sample)
        data = data.select(range(samples))
    model = ETC(args)

    logger.info("start inference")
    progress = tqdm(
        range(len(data)),
        desc=f"inference {args.dataset}",
        total=len(data),
        dynamic_ncols=True,
        mininterval=1.0,
        leave=True,
        file=sys.stdout,
    )
    for i in progress:
        last_counter = copy(model.counter) 
        entry = data[i] 
        if entry["qid"] in completed_qids:
            continue
        pred =  model.inference(entry["question"], entry["demo"], entry["case"])
        pred = pred.strip()
        ret = {
            "qid": entry["qid"], 
            "prediction": pred,
        }
        if args.use_counter:
            ret.update(model.counter.calc(last_counter)) 
        output_file.write(json.dumps(ret, ensure_ascii=False)+"\n")
        output_file.flush()
    

if __name__ == "__main__":
    with torch.no_grad():
        main()
