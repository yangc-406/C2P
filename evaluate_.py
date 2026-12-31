import os
import json
import argparse
import sys
import logging
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from rouge_score import rouge_scorer
from data import StrategyQA, WikiMultiHopQA, HotpotQA, IIRC, BIOASQ, PubmedQA, NaturalQuestions, PopQA, TriviaQA, WebQuestions
from transformers import AutoTokenizer, AutoModelForCausalLM 

logging.basicConfig(level=logging.INFO) 
logger = logging.getLogger(__name__)

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", type=str, required=True)
    tmp = parser.parse_args()
    config_path = os.path.join(tmp.dir, "config.json")
    if not os.path.exists(config_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(script_dir, "config", tmp.dir, "config.json")
    with open(config_path, "r") as f:
        args = json.load(f)
    args = argparse.Namespace(**args)
    args.output_dir = tmp.dir
    return args


def regenerate_answer(cot, tokenizer, model, case, demo):
    # print("##### origin #####")
    # print(cot)
    split_words = ["Question:", "#10000000", "Note:"]
    # split_words = ["Question:", "#10000000", "\n"]
    for word in split_words:
        pos = cot.find(word)
        if pos != -1 and pos > 0:
            cot = cot[:pos]
    if "the answer is" in cot:
        return cot 

    cot += " So the answer is "
    prompt = "".join([d["case"]+"\n" for d in demo])
    prompt += case + " " + cot
    input_ids = tokenizer.encode(prompt, return_tensors="pt")
    input_ids = input_ids.to(model.device)
    input_length = input_ids.shape[1]
    attention_mask = torch.ones_like(input_ids)
    outputs = model.generate(
        input_ids = input_ids, 
        attention_mask = attention_mask, 
        max_new_tokens = 20)
    generated_tokens = outputs[:, input_length:]
    text = tokenizer.decode(generated_tokens[0])
    text = cot + text.strip()
    for word in split_words:
        pos = text.find(word)
        if pos != -1:
            text = text[:pos] 
    return text


def main():
    args = get_args()
    logger.info(f"{args}")
    
    if args.dataset == 'strategyqa':
        data = StrategyQA(args.data_path)
    elif args.dataset == '2wikimultihopqa':
        data = WikiMultiHopQA(args.data_path)
    elif args.dataset == 'hotpotqa':
        data = HotpotQA(args.data_path)
    elif args.dataset == 'iirc':
        data = IIRC(args.data_path)
    elif args.dataset == 'bioasq_7b_yesno':
        data = BIOASQ(args.data_path)
    elif args.dataset == 'pubmedQA':
        data = PubmedQA(args.data_path)
    elif args.dataset == 'nq':
        data = NaturalQuestions(args.data_path)
    elif args.dataset == 'popqa':
        data = PopQA(args.data_path)
    elif args.dataset == 'triviaqa':
        data = TriviaQA(args.data_path)
    elif args.dataset == 'web_questions':
        data = WebQuestions(args.data_path)
    else:
        raise NotImplementedError
    data.format(fewshot=args.fewshot)

    dataset = {}
    for i in range(len(data.dataset)):
        t = data.dataset[i]
        dataset[t["qid"]] = [
        # dataset[i] = [
            t["answer"], 
            t["answer_id"] if "answer_id" in t else None,
            t["case"] if "case" in t else None
        ]

    metrics = ["EM", "F1", "Precision", "Recall", "Accuracy"]  
    if "use_counter" not in args or args.use_counter:
        count_list = ["retrieve_count", "generate_count", "hallucinated_count", "token_count", "sentence_count"]
        metrics += count_list
    value = [[] for _ in range(len(metrics))]
    with open(os.path.join(args.output_dir, "output.txt"), "r") as fin:
        lines = fin.readlines()
    
    need_generate = args.dataset in ['2wikimultihopqa', "hotpotqa", "iirc", "strategyqa", "bioasq_7b_yesno", "medmcqa", "pubmedQA", "nq", "popqa", "triviaqa", "web_questions"] 
    if need_generate:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
        model = AutoModelForCausalLM.from_pretrained(args.model_name_or_path, device_map="balanced",
                                                     trust_remote_code = "falcon" in args.model_name_or_path)
        demo = data.dataset[0]["demo"]

    pred_out = open(f"{args.output_dir}/details.txt", "w")
    
    total_correct = 0  
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rouge1_scores = []
    rouge2_scores = []
    rougeL_scores = []
    trigger_token_indices_by_qid = []
    trigger_token_indices_all = []
    trigger_token_indices_by_order = {}

    for line in tqdm(
        lines,
        desc=f"evaluate {args.dataset}",
        total=len(lines),
        dynamic_ncols=True,
        mininterval=1.0,
        leave=True,
        file=sys.stdout,
    ):
        rd = json.loads(line)
        qid = rd["qid"]
        pred = rd["prediction"]
        trigger_token_indices = rd.get("trigger_token_indices", [])
        trigger_token_indices_by_qid.append({
            "qid": qid,
            "trigger_token_indices": trigger_token_indices,
        })
        trigger_token_indices_all.extend(trigger_token_indices)
        for trigger_order, token_index in enumerate(trigger_token_indices, start=1):
            trigger_token_indices_by_order.setdefault(trigger_order, []).append(token_index)
        ground_truth, ground_truth_id, case = dataset[qid]
        if need_generate:
            pred = regenerate_answer(pred, tokenizer, model, case, demo) 
        pred = data.get_real_prediction(pred)

        em_ret = data.exact_match_score(pred, ground_truth, ground_truth_id)
        f1_ret = data.f1_score(pred, ground_truth, ground_truth_id)
        
        value[0].append(em_ret["correct"])
        for i, k in enumerate(f1_ret.keys()):
            value[i+1].append(f1_ret[k])

        if em_ret["correct"]:
            total_correct += 1  

        if "use_counter" not in args or args.use_counter:
            for i, k in enumerate(count_list):
                value[i+5].append(rd[k])
        
        # ROUGE evaluation
        if isinstance(ground_truth, list):
            gt_for_rouge = [str(g).strip().lower() for g in ground_truth if g]
        else:
            gt_for_rouge = [str(ground_truth).strip().lower()]
        pred_lower = pred.strip().lower()
        if pred_lower and gt_for_rouge:
            best_r1, best_r2, best_rL = -1.0, -1.0, -1.0
            for ref in gt_for_rouge:
                scores = scorer.score(ref, pred_lower)
                if scores['rouge1'].fmeasure > best_r1:
                    best_r1 = scores['rouge1'].fmeasure
                    best_r2 = scores['rouge2'].fmeasure
                    best_rL = scores['rougeL'].fmeasure
            rouge1_scores.append(best_r1)
            rouge2_scores.append(best_r2)
            rougeL_scores.append(best_rL)
        else:
            rouge1_scores.append(0.0)
            rouge2_scores.append(0.0)
            rougeL_scores.append(0.0)

        detail = {
            "qid": qid, 
            "final_pred": pred,
            "EM": str(em_ret["correct"]), 
            "F1": str(f1_ret["f1"]),
            "trigger_token_indices": trigger_token_indices,
            "attention_drop_max": rd.get("attention_drop_max", 0.0),
            "attention_drop_values": rd.get("attention_drop_values", []),
            "attention_drop_trigger_values": rd.get("attention_drop_trigger_values", []),
        }
        pred_out.write(json.dumps(detail)+"\n")

    acc = total_correct / len(lines)  
    ret = []
    for i, metric in enumerate(metrics):
        if metric == "Accuracy":
            ret.append([metric, acc]) 
        else:
            val = np.array(value[i])
            ret.append([metric, val.mean()])

    # ROUGE metrics
    if rouge1_scores:
        rouge1_avg = np.mean(rouge1_scores)
        rouge2_avg = np.mean(rouge2_scores)
        rougeL_avg = np.mean(rougeL_scores)
        rouge_avg = (rouge1_avg + rouge2_avg + rougeL_avg) / 3.0
        ret.append(["ROUGE-1", rouge1_avg])
        ret.append(["ROUGE-2", rouge2_avg])
        ret.append(["ROUGE-L", rougeL_avg])
        ret.append(["ROUGE-Avg", rouge_avg])

    ret.append([
        "trigger_token_indices",
        json.dumps(trigger_token_indices_by_qid, ensure_ascii=False),
    ])
    ret.append([
        "trigger_token_index_avg",
        float(np.mean(trigger_token_indices_all)) if trigger_token_indices_all else 0.0,
    ])
    ret.append([
        "trigger_token_index_avg_by_order",
        json.dumps({
            str(trigger_order): float(np.mean(token_indices))
            for trigger_order, token_indices in sorted(trigger_token_indices_by_order.items())
        }, ensure_ascii=False),
    ])

    df = pd.DataFrame(ret)
    df.to_csv(f"{args.output_dir}/result.tsv", index=False, header=False)

    # Print ROUGE to console
    if rouge1_scores:
        print(f"\n{'='*50}")
        print(f"ROUGE-1: {rouge1_avg:.4f}")
        print(f"ROUGE-2: {rouge2_avg:.4f}")
        print(f"ROUGE-L: {rougeL_avg:.4f}")
        print(f"ROUGE-Avg: {rouge_avg:.4f}")
        print(f"{'='*50}")


if __name__ == "__main__":
    with torch.no_grad():
        main()
