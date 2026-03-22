import os
import pickle
import datasets
import random
import transformers
from datasets import Dataset

class TokenizerWrapper:
    def __init__(self, input_ids):
        self.input_ids = input_ids


def _load_dataset_with_fallback(local_path, dataset_name, subset, split, **kwargs):
    if os.path.exists(local_path):
        return datasets.load_dataset(local_path, subset, split=split, **kwargs)
    return datasets.load_dataset(dataset_name, subset, split=split, **kwargs)


def _load_wikitext_split(split):
    cache_root = "/root/.cache/huggingface/datasets/wikitext/wikitext-2-raw-v1/0.0.0"
    if os.path.isdir(cache_root):
        revisions = sorted(
            name for name in os.listdir(cache_root)
            if os.path.isdir(os.path.join(cache_root, name))
        )
        if revisions:
            arrow_path = os.path.join(cache_root, revisions[-1], f"wikitext-{split}.arrow")
            if os.path.isfile(arrow_path):
                return Dataset.from_file(arrow_path)
    return _load_dataset_with_fallback('./datasets/wikitext', 'wikitext', 'wikitext-2-raw-v1', split)


def get_wikitext2(nsamples, seqlen, tokenizer, eval_mode=False):
    if eval_mode:
        testdata = _load_wikitext_split('test')
        texts = [text for text in testdata['text'] if text]
        testenc = tokenizer("\n\n".join(texts), return_tensors='pt')
        return testenc
    else:
        traindata = _load_wikitext_split('train')
        texts = [text.strip() for text in traindata['text'] if text and text.strip()]
        trainenc = tokenizer("\n\n".join(texts), return_tensors='pt')
        trainloader = []
        for _ in range(nsamples):
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            tar = inp.clone()
            tar[:, :-1] = -100
            trainloader.append((inp, tar))
        return trainloader


def get_c4_new(nsamples, seqlen, tokenizer, eval_mode=False):
    if eval_mode:
        valdata = _load_dataset_with_fallback(
            './datasets/allenai/c4',
            'allenai/c4',
            None,
            'validation',
            data_files={'validation': 'en/c4-validation.00000-of-00008.json.gz'},
        )
        valenc = tokenizer(' '.join(valdata[:1100]['text']), return_tensors='pt')
        valenc = valenc.input_ids[:, :(256 * seqlen)]
        valenc = TokenizerWrapper(valenc)
        return valenc
    else:
        traindata = _load_dataset_with_fallback(
            './datasets/allenai/c4',
            'allenai/c4',
            None,
            'train',
            data_files={'train': 'en/c4-train.00000-of-01024.json.gz'},
        )
        trainloader = []
        for _ in range(nsamples):
            while True:
                i = random.randint(0, len(traindata) - 1)
                trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
                if trainenc.input_ids.shape[1] >= seqlen:
                    break
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            tar = inp.clone()
            tar[:, :-1] = -100
            trainloader.append((inp, tar))
        return trainloader


def get_ptb_new(nsamples, seqlen, tokenizer, eval_mode=False):
    if eval_mode:
        testdata = _load_dataset_with_fallback('./datasets/ptb_text_only', 'ptb_text_only', 'penn_treebank', 'test')
        testenc = tokenizer(" ".join(testdata['sentence']), return_tensors='pt')
        return testenc
    else:
        traindata = _load_dataset_with_fallback('./datasets/ptb_text_only', 'ptb_text_only', 'penn_treebank', 'train')
        trainenc = tokenizer(" ".join(traindata['sentence']), return_tensors='pt')
        trainloader = []
        for _ in range(nsamples):
            i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
            j = i + seqlen
            inp = trainenc.input_ids[:, i:j]
            tar = inp.clone()
            tar[:, :-1] = -100
            trainloader.append((inp, tar))
        return trainloader


def get_pile(nsamples, seqlen, tokenizer):
    traindata = _load_dataset_with_fallback("./datasets/pile-val-backup", "mit-han-lab/pile-val-backup", None, "validation")
    trainenc = tokenizer("\n\n".join(traindata['text'][:1000]), return_tensors='pt')
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader


def get_loaders(
    args, name, tokenizer, nsamples=128, seqlen=2048, eval_mode=False
):
    if 'wikitext2' in name:
        dataset = get_wikitext2(nsamples, seqlen, tokenizer, eval_mode)
    elif 'ptb' in name:
        dataset = get_ptb_new(nsamples, seqlen, tokenizer, eval_mode)
    elif 'c4' in name:
        dataset = get_c4_new(nsamples, seqlen, tokenizer, eval_mode)
    elif 'pile' in name:
        dataset = get_pile(nsamples, seqlen, tokenizer)

    if 'c4' in name and eval_mode:
        dataset = dataset.input_ids
        dataset = TokenizerWrapper(dataset)
    return dataset
