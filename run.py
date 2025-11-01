import collections
import logging
import os
import sys
import csv
import glob
from dataclasses import dataclass, field
from typing import Optional

import transformers
import numpy as np
import torch
# from torch.utils.tensorboard import SummaryWriter

from transformers import (BertTokenizerFast, BertModel, Trainer,
                          TrainingArguments, BertConfig, BertLMHeadModel)

from transformers.hf_argparser import HfArgumentParser
from transformers import EvalPrediction, set_seed

from dataprocess.data_processor import UniRelDataProcessor
from dataprocess.dataset import UniRelDataset, UniRelSpanDataset

from model.model_transformers import  UniRelModel
from dataprocess.data_extractor import *
from dataprocess.data_metric import *

os.environ["TOKENIZERS_PARALLELISM"] = "false"

DataProcessorDict = {
    "nyt_all_sa": UniRelDataProcessor,
    "unirel_span": UniRelDataProcessor
}

DatasetDict = {
    "nyt_all_sa": UniRelDataset,
    "unirel_span": UniRelSpanDataset 
}

ModelDict = {
    "nyt_all_sa": UniRelModel,
    "unirel_span": UniRelModel
}

PredictModelDict = {
    "nyt_all_sa": UniRelModel,
    "unirel_span": UniRelModel
}

DataMetricDict = {
    "nyt_all_sa": unirel_metric,
    "unirel_span": unirel_span_metric
}

PredictDataMetricDict = {
    "nyt_all_sa": unirel_metric,
    "unirel_span": unirel_span_metric

}

DataExtractDict = {
    "nyt_all_sa": unirel_extractor,
    "unirel_span": unirel_span_extractor

}

LableNamesDict = {
    "nyt_all_sa": [ "tail_label"],
    "unirel_span":["head_label", "tail_label", "span_label"],
}

InputFeature = collections.namedtuple(
    "InputFeature", ["input_ids", "attention_mask", "token_type_ids", "label"])

# 配置logging同时输出到文件和控制台
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/nyt.log', mode='w', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)

logger = transformers.utils.logging.get_logger(__name__)

# 获取 transformers 根 logger
transformers_logger = logging.getLogger("transformers")

# 让 transformers 的 log 冒泡到 root logger
transformers_logger.propagate = True

for name in logging.root.manager.loggerDict:
    if name.startswith("transformers"):
        logging.getLogger(name).propagate = True
        logging.getLogger(name).setLevel(logging.INFO)

class MyCallback(transformers.TrainerCallback):
    "A callback that prints a message at the beginning of training"

    def on_epoch_begin(self, args, state, control, **kwargs):
        print("Epoch start")


    def on_epoch_end(self, args, state, control, **kwargs):
        print("Epoch end")



@dataclass
class RunArguments:
    """Arguments pretraining to which model/config/tokenizer we are going to continue training, or train from scratch.
    """
    model_dir: Optional[str] = field(
        default=None,
        metadata={
            "help":
            "The model checkpoint for weights initialization."
            "Don't set if you want to train a model from scratch."
        })
    config_path: Optional[str] = field(
        default=None,
        metadata={
            "help":
            "The configuration file of initialization parameters."
            "If `model_dir` has been set, will read `model_dir/config.json` instead of this path."
        })
    vocab_path: Optional[str] = field(
        default=None,
        metadata={
            "help":
            "The vocabulary for tokenzation."
            "If `model_dir` has been set, will read `model_dir/vocab.txt` instead of this path."
        })
    dataset_dir: str = field(
        metadata={"help": "Directory where data set stores."}, default=None)
    max_seq_length: Optional[int] = field(
        default=100,
        metadata={
            "help":
            "The maximum total input sequence length after tokenization. Longer sequences"
            "will be truncated. Default to the max input length of the model."
        })
    task_name: str = field(metadata={"help": "Task name"},
                           default=None)
    do_test_all_checkpoints: bool = field(
        default=False,
        metadata={"help": "Whether to test all checkpoints by test_data"})
    test_data_type: str = field(
        metadata={"help": "Which data type to test: nyt_all_sa"},
        default=None)
    train_data_nums: int = field(
        metadata={"help": "How much data to train the model."}, default=-1)
    test_data_nums: int = field(metadata={"help": "How much data to test."},
                                default=-1)
    dataset_name: str = field(
        metadata={"help": "The dataset you want to test"}, default=-1)
    threshold: float = field(
        metadata={"help": "The threhold when do classify prediction"},
        default=-1)
    test_data_path: str = field(
        metadata={"help": "Test specific data"},
        default=None)
    checkpoint_dir : str = field(
        metadata={"help": "Test with specififc trained checkpoint"},
        default=None
    )
    is_additional_att: bool = field(
        metadata={"help": "Use additonal attention layer upon BERT"},
        default=False)
    is_separate_ablation: bool = field(
        metadata={"help": "Seperate encode text and predicate to do ablation study"},
        default=False)

import random
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__ == '__main__':
    #sys.argv = ["run.py", "add_scripts/shell.json"]
    #os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    #os.environ["WANDB_DISABLED"] = "true"
    parser = HfArgumentParser((RunArguments, TrainingArguments))
    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        run_args, training_args = parser.parse_json_file(
            json_file=os.path.abspath(sys.argv[1]))
    else:
        run_args, training_args = parser.parse_args_into_dataclasses()

    if (os.path.exists(training_args.output_dir)
            and os.listdir(training_args.output_dir) and training_args.do_train
            and not training_args.overwrite_output_dir):
        raise ValueError(
            f"Output directory ({training_args.output_dir}) already exists and not empty."
            "Use --overwrite_output_dir to overcome.")

    set_seed(training_args.seed)

    training_args: TrainingArguments
    run_args: RunArguments


    # Initialize configurations and tokenizer. 
    added_token = [f"[unused{i}]" for i in range(1, 17)]
    # If use unused to do ablation, should uncomment this
    # added_token = [f"[unused{i}]" for i in range(1, 399)]
    tokenizer = BertTokenizerFast.from_pretrained(
        "bert-base-cased",  # cased:区分大小写  uncased:不区分大小写
        additional_special_tokens=added_token,
        do_basic_tokenize=False)    # 设置为 False 表示 直接使用 WordPiece 分词（更贴近预训练时的处理）[查]
    transformers.utils.logging.set_verbosity_info() # 把日志输出级别设置为 INFO，会显示训练进度、评估指标、模型加载情况等信息。
    transformers.utils.logging.enable_default_handler() # 启用默认的日志处理器，把日志输出到控制台（stdout）。
    transformers.utils.logging.enable_explicit_format() # 让日志输出格式更详细，比如带时间戳、日志级别等，而不仅仅是纯文本。
    logger.info("Training parameter %s", training_args)

    # Setup logging # logging.basicConfig:配置 Python 的日志系统输出格式。
    # format：指定日志输出的格式。
    # %(asctime)s → 日志时间戳 # %(levelname)s → 日志等级（INFO、WARNING、ERROR 等）
    # %(name)s → 记录器的名字（一般是模块名）# %(message)s → 实际输出的信息
    # datefmt：时间戳的格式，这里是 月/日/年 时:分:秒。
    # level=logging.INFO：设置日志级别为 INFO，表示会输出 INFO 及以上级别 的日志（WARNING、ERROR、CRITICAL 也会显示，但 DEBUG 不会显示）。
    #    输出类似： 09/21/2025 10:21:53 - INFO - __main__ - Training started
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -    %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO)

    # Log on each process the small summary:
    # 用日志系统输出一条 警告（WARNING）级别 的信息，内容是训练环境的概况：
    # training_args.local_rank → 当前进程在分布式训练中的 rank（如果是单机单卡，通常是 -1）。
    # training_args.device → 当前进程使用的设备（如 cuda:0 或 cpu）。
    # training_args.n_gpu → 当前可用的 GPU 数量。
    # bool(training_args.local_rank != -1) → 是否是分布式训练（True 表示多卡 / 分布式，False 表示单卡/单机）。
    # training_args.fp16 → 是否开启 混合精度（16-bit float, FP16）训练，一般用来加速并节省显存。
    # 输出类似： 09/21/2025 10:21:53 - WARNING - __main__ - Process rank: -1, device: cuda:0, n_gpu: 1 distributed training: False, 16-bits training: True
    logger.warning(
        f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}"
        +
        f"distributed training: {bool(training_args.local_rank != -1)}, 16-bits training: {training_args.fp16}"
    )

    # Initialize Dataset-sensitive class/function
    dataset_name = run_args.dataset_name
    DataProcessorType = DataProcessorDict[run_args.test_data_type]
    metric_type = DataMetricDict[run_args.test_data_type]
    predict_metric_type = PredictDataMetricDict[run_args.test_data_type]
    DatasetType = DatasetDict[run_args.test_data_type]
    ExtractType = DataExtractDict[run_args.test_data_type]
    ModelType = ModelDict[run_args.test_data_type]
    PredictModelType = PredictModelDict[run_args.test_data_type]
    training_args.label_names = LableNamesDict[run_args.test_data_type] # LableNamesDict = {..."unirel_span":["head_label", "tail_label", "span_label"]}

    # Load data
    data_processor = DataProcessorType(root=run_args.dataset_dir,
                                       tokenizer=tokenizer,
                                       dataset_name=run_args.dataset_name)
    train_samples = data_processor.get_train_sample(
        token_len=run_args.max_seq_length, data_nums=run_args.train_data_nums)
    dev_samples = data_processor.get_dev_sample(
        token_len=150, data_nums=run_args.test_data_nums)
    
    # For special experiment wants to test on specific testset
    if run_args.test_data_path is not None:
        test_samples = data_processor.get_specific_test_sample(
            data_path=run_args.test_data_path, token_len=150, data_nums=run_args.test_data_nums)
    else:
        test_samples = data_processor.get_test_sample(
            
            token_len=150, data_nums=run_args.test_data_nums)

    # Train with fixed sentence length of 100
    train_dataset = DatasetType(
        train_samples,
        data_processor,
        tokenizer,
        mode='train',
        ignore_label=-100,
        model_type='bert',
        ngram_dict=None,
        max_length=run_args.max_seq_length + 2,
        predict=False,
        eval_type="train",
    )
    # 150 is big enough for both NYT and WebNLG testset
    dev_dataset = DatasetType(
        dev_samples,
        data_processor,
        tokenizer,
        mode='dev',
        ignore_label=-100,
        model_type='bert',
        ngram_dict=None,
        max_length=150 + 2,
        predict=True,
        eval_type="eval"
    )
    test_dataset = DatasetType(
        test_samples,
        data_processor,
        tokenizer,
        mode='test',
        ignore_label=-100,
        model_type='bert',
        ngram_dict=None,
        max_length=150 + 2,
        predict=True,
        eval_type="test"
    )

    config = BertConfig.from_pretrained(run_args.model_dir,
                                        finetuning_task=run_args.task_name)
    config.threshold = run_args.threshold
    config.num_labels = data_processor.num_labels
    config.num_rels = data_processor.num_rels
    config.is_additional_att = run_args.is_additional_att
    config.is_separate_ablation = run_args.is_separate_ablation
    config.test_data_type = run_args.test_data_type


    model = ModelType(config=config, model_dir=run_args.model_dir)
    model.resize_token_embeddings(len(tokenizer))

    def new_unirel_span_metric(p: EvalPrediction):
        token_len = dev_dataset.max_length - 2

        state_dict = {"p": 0, "c": 0, "g": 0}
        e2e_state_dict = {"p": 0, "c": 0, "g": 0}
        e2e_tail_state_dict = {"p": 0, "c": 0, "g": 0}
        e2e_plain_state_dict = {"p": 0, "c": 0, "g": 0}
        h2r_state_dict = {"p": 0, "c": 0, "g": 0}
        t2r_state_dict = {"p": 0, "c": 0, "g": 0}

        idx2pred = dev_dataset.data_processor.idx2pred
        extract_data = []
        path = os.path.join(training_args.output_dir, '_predict_sard.json')

        head_preds, tail_preds, span_preds = p.predictions
        head_labels, tail_labels, span_labels = p.label_ids
        # NOTE: This is only for test!
        # head_preds, tail_preds, span_preds = predictions.label_ids
        curr_data_idx = 0
        # for tail_pred, tail_label in zip(tail_preds, tail_labels):

        for head_pred, tail_pred, span_pred in zip(head_preds, tail_preds, span_preds):
            input_ids = dev_dataset[curr_data_idx]["input_ids"]
            text = dev_dataset.texts[curr_data_idx]
            spo_list = dev_dataset.spo_lists[curr_data_idx]
            spo_span_list = dev_dataset.spo_span_lists[curr_data_idx]
            gold_spo_text = set()
            # Extract golden triples with same tokenizer 
            for spo in spo_span_list:
                rel_str = dev_dataset.data_processor.idx2pred[spo[1]]   # rel_str：关系类型的原名
                left_str = tokenizer.decode(input_ids[spo[0][0]+1:spo[0][1]+1]) # 头实体mention
                right_str = tokenizer.decode(input_ids[spo[2][0]+1:spo[2][1]+1])   # 尾实体mention
                gold_spo_text.add((left_str, rel_str, right_str))
            
            curr_data_idx += 1

            pred_spo_text = set()
            # s2s: entity-entity(以start token为基准)
            # s_h2r: entity-relation（以start token为基准）
            # s_t2r: relation-entity（以start token为基准）
            s_h2r, s2s = get_e2r(head_pred, token_len)
            s_t2r, _ = get_e2r(head_pred.T, token_len)
            # e2e: entity-entity(以end token为基准)
            # e_h2r:entity-relation（以end token为基准）
            # e_t2r:relation-entity（以end token为基准）
            e_h2r, e2e = get_e2r(tail_pred, token_len)
            e_t2r, _ = get_e2r(tail_pred.T, token_len)
            start2span, end2span = get_span_att(span_pred, token_len)
            for l, r in e2e:
                if l not in e_h2r or r not in e_t2r:
                    continue
                if l not in end2span or r not in end2span:
                    continue
                l_spans, r_spans = end2span[l], end2span[r]
                for l_span in l_spans:
                    for r_span in r_spans:
                        l_s, r_s = l_span[0], r_span[0]
                        if (l_s, r_s) not in s2s:
                            continue
                        if l_s not in s_h2r or r_s not in s_t2r:
                            continue
                        common_rels = set(s_h2r[l_s])& set(s_t2r[r_s]) & set(e_h2r[l]) & set(e_t2r[r])
                        # l_span_new = (l_span[0]+1, l_span[1])
                        # r_span_new = (r_span[0]+1, r_span[1])
                        l_span_new = (l_span[0], l_span[1])
                        r_span_new = (r_span[0], r_span[1])
                        for rel in common_rels:
                            pred_spo_text.add((
                                tokenizer.decode(input_ids[l_span_new[0]:l_span_new[1]+1]),
                                idx2pred[rel],
                                tokenizer.decode(input_ids[r_span_new[0]:r_span_new[1]+1])
                            ))
                    
            state_dict["p"] += len(pred_spo_text)
            state_dict["g"] += len(gold_spo_text)
            state_dict["c"] += len(pred_spo_text & gold_spo_text)
            # if len(pred_spo_text & gold_spo_text) != len(gold_spo_text):
            #     print("problem")

            extract_data.append({
                "text": text,
                "gold_spo_list": list(spo_list),
                "pred_spo_list": list(pred_spo_text),
            })
        # print(calculate_f1(state_dict))
        print(f"state_dict is : {state_dict}")
        all_metric_results = calculate_f1(state_dict, 'all')
        print(f"\nall:  {state_dict} \n {calculate_f1(state_dict, 'all')}")
        with open(path, "w") as wp:
            json.dump(extract_data, wp, indent=2, ensure_ascii=False)

        return {
            "all-prec": all_metric_results["all-prec"],
            "all-recall": all_metric_results["all-recall"],
            "all-f1": all_metric_results["all-f1"]
        }

    if training_args.do_train:
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=dev_dataset,
            compute_metrics=new_unirel_span_metric,
        )
        train_result = trainer.train()
        # trainer.save_model(
            #output_dir=f"{trainer.args.output_dir}/checkpoint-final/")
        output_train_file = os.path.join(training_args.output_dir,
                                         "train_results.txt")
        # trainer.evaluate()
        if trainer.is_world_process_zero():
            with open(output_train_file, "w") as writer:
                logger.info("***** Train Results *****")
                for key, value in sorted(train_result.metrics.items()):
                    logger.info(f"  {key} = {value}")
                    print(f"{key} = {value}", file=writer)

    '''results = dict()
    if run_args.do_test_all_checkpoints:
        if run_args.checkpoint_dir is None:
            checkpoints = list(
                os.path.dirname(c) for c in sorted(
                    glob.glob(
                        f"{training_args.output_dir}/checkpoint-*/{transformers.file_utils.WEIGHTS_NAME}",
                        recursive=True)))
        else:
            checkpoints = [run_args.checkpoint_dir] 
        logger.info(f"Test the following checkpoints: {checkpoints}")
        best_f1 = 0
        best_checkpoint = None
        # Find best model on devset
        for checkpoint in checkpoints:
            logger.info(checkpoint)
            print(checkpoint)
            output_dir = os.path.join(training_args.output_dir, checkpoint.split("/")[-1])
            if not os.path.isdir(output_dir):
                os.makedirs(output_dir)
            global_step = checkpoint.split("-")[1]
            prefix = checkpoint.split(
                "/")[-1] if checkpoint.find("checkpoint") != -1 else ""
            model = PredictModelType.from_pretrained(checkpoint, config=config)
            trainer = Trainer(model=model,
                              args=training_args,
                              eval_dataset=dev_dataset,
                              callbacks=[MyCallback])

            # eval_res = trainer.evaluate(
            #     eval_dataset=dev_dataset, metric_key_prefix="test")
            # result = {f"{k}_{global_step}": v for k, v in eval_res.items()}
            # results.update(result)
            dev_predictions = trainer.predict(dev_dataset)
            p,r,f1 =  ExtractType(tokenizer, dev_dataset, dev_predictions, output_dir)
            if f1 > best_f1:
                best_f1 = f1
                best_checkpoint = checkpoint'''

    best_checkpoint = list(
            os.path.dirname(c) for c in sorted(
                glob.glob(
                    f"{training_args.output_dir}/checkpoint-*/{transformers.file_utils.WEIGHTS_NAME}",
                    recursive=True)))
    if len(best_checkpoint) > 0:
        best_checkpoint = best_checkpoint[0]
    # Do test
    #logger.info(f"Best checkpoint at {best_checkpoint} with f1 = {best_f1}")
    model = PredictModelType.from_pretrained(best_checkpoint, config=config)
    trainer = Trainer(model=model,
                        args=training_args,
                        eval_dataset=dev_dataset,
                        callbacks=[MyCallback])

    test_prediction = trainer.predict(test_dataset)
    output_dir = os.path.join(training_args.output_dir, best_checkpoint.split("/")[-1])
    ExtractType(tokenizer, test_dataset, test_prediction, output_dir)
            
    print("Here I am")