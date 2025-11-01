import torch
import dataclasses
from typing import Optional
from torch import nn

from transformers import (PreTrainedModel, BertPreTrainedModel, BertConfig,
                          BertTokenizerFast)
from transformers.file_utils import ModelOutput
from transformers.models.bert.modeling_bert import BertOnlyMLMHead, BertOnlyNSPHead, BertForMaskedLM, BertLMHeadModel
from .modify_bert import BertModel

@dataclasses.dataclass
class UniRelOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    head_preds: Optional[torch.FloatTensor] = None
    tail_preds: Optional[torch.FloatTensor] = None
    span_preds: Optional[torch.FloatTensor] = None

class UniRelModel(BertPreTrainedModel):
    """
    Model for learning Interaction Map
    """
    def __init__(self, config, model_dir=None):
        super(UniRelModel, self).__init__(config=config)
        self.config = config
        if model_dir is not None:
            self.bert = BertModel.from_pretrained(model_dir, config=config)
        else:
            self.bert = BertModel(config)
        
        # Easy debug
        self.tokenizer = BertTokenizerFast.from_pretrained(
            "bert-base-cased", do_basic_tokenize=False)

        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        
        # Abaltion experiment
        if config.is_additional_att or config.is_separate_ablation:
            self.key_linear = nn.Linear(768, 64)
            self.value_linear = nn.Linear(768, 64)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        token_len_batch=None,
        labels=None,
        head_label=None,
        tail_label=None,
        span_label=None,
        position_ids=None,
        head_mask=None,
        inputs_embeds=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        tail_logits = None
        # For span extraction
        head_logits= None
        span_logits = None
        # 
        if not self.config.is_separate_ablation:
            # Encoding the sentence and relations simultaneously, and using the inside Attention score  # 继承BertPreTrainedModel
            outputs = self.bert(
                            input_ids=input_ids,    # shape:[bsz, max_seq_len + num_rels + 2]
                            attention_mask=attention_mask,  # shape:[bsz, max_seq_len + num_rels + 2]，指定哪些tokens参与attention计算
                            token_type_ids=token_type_ids, # 用于bert的segment_embedding,这里是将text与rel_type进行了分隔，前者为0，后者为1
                            position_ids=position_ids,  # position_embedding的索引，默认情况下bert会默认生成0,1,2...
                            head_mask=head_mask,    # shape:[num_layers, num_attention_heads]， 控制哪些attention head参与计算
                            inputs_embeds=inputs_embeds, # shape:[bsz, seq_len, hidden_size]，如果不想输入Input_ids而是直接输入embeddings可以用这个参数
                            output_attentions=False,    # 是否返回每一层的attention权重矩阵
                            output_attentions_scores=True,  # 定制化参数（见modify_bert.py）
                            output_hidden_states=output_hidden_states,  # 是否返回每一层的hidden states
                            return_dict=return_dict)    # 控制返回结果的格式
            attentions_scores = outputs.attentions_scores[-1]   # outputs.attention_scores的shape: 12(num_layers) * [bsz, num_heads, seq_len, seq_len]  # 这里是取最后一个bert层的注意力矩阵(注意attention_scores是未进行softmax的原始分数)
            BATCH_SIZE, ATT_HEADS, ATT_LEN, _ = attentions_scores.size()    # attentions_scores的shape: [bsz, num_heads, seq_len, seq_len]
            ATT_LAYERS = len(attentions_scores)
            if self.config.test_data_type == "unirel_span": # 将 12 个注意力头分为 3 组，对每组注意力矩阵取平均以提取不同特征，对应head、tail和span
                head_logits = nn.Sigmoid()(
                        attentions_scores[:, :4, :, :].mean(1)
                    )   # head_logits的shape: [bsz, seq_len, seq_len] (少了第1维)
                tail_logits = nn.Sigmoid()(
                        attentions_scores[:, 4:8, :, :].mean(1)
                    )
                span_logits = nn.Sigmoid()(
                        attentions_scores[:, 8:, :, :].mean(1)
                    )
            else:
                tail_logits = nn.Sigmoid()(
                        attentions_scores[:, :, :, :].mean(1)
                    )
        else:
            # Encoding the sentence and relations in a separate manner, and add another attention layer
            TOKEN_LEN = token_len_batch[0]
            text_outputs = self.bert(
                            input_ids=input_ids[:, :TOKEN_LEN],
                            attention_mask=attention_mask[:, :TOKEN_LEN],
                            token_type_ids=token_type_ids[:, :TOKEN_LEN],
                            position_ids=position_ids,
                            head_mask=head_mask,
                            inputs_embeds=None,
                            output_attentions=False,
                            output_attentions_scores=False,
                            output_hidden_states=output_hidden_states,
                            return_dict=return_dict)
            pred_outputs = self.bert(
                            input_ids=input_ids[:, TOKEN_LEN:],
                            attention_mask=attention_mask[:, TOKEN_LEN:],
                            token_type_ids=token_type_ids[:, TOKEN_LEN:],
                            position_ids=position_ids,
                            head_mask=head_mask,
                            inputs_embeds=None,
                            output_attentions=False,
                            output_attentions_scores=False,
                            output_hidden_states=output_hidden_states,
                            return_dict=return_dict)

            last_hidden_state = torch.cat((text_outputs.last_hidden_state, pred_outputs.last_hidden_state), -2)
            key_layer = self.key_linear(last_hidden_state)
            value_layer = self.value_linear(last_hidden_state)
            tail_logits = nn.Sigmoid()(torch.matmul(key_layer, value_layer.permute(0, 2,1)))

        loss = None

        if tail_label is not None:
            tail_loss = nn.BCELoss()(tail_logits.float().reshape(-1),
                                    tail_label.reshape(-1).float())
            if loss is None:
                loss = tail_loss
            else:
                loss += tail_loss
        if head_label is not None:
            head_loss = nn.BCELoss()(head_logits.float().reshape(-1),
                                    head_label.reshape(-1).float())
            if loss is None:
                loss = head_loss
            else:
                loss += head_loss
        if span_label is not None:
            span_loss = nn.BCELoss()(span_logits.float().reshape(-1),
                                    span_label.reshape(-1).float())
            if loss is None:
                loss = span_loss
            else:
                loss += span_loss
        if tail_logits is not None:
            tail_predictions = tail_logits > self.config.threshold
        else:
            tail_predictions = None
        if head_logits is not None:
            head_predictions = head_logits > self.config.threshold
        else:
            head_predictions = None
        if span_logits is not None:
            span_predictions = span_logits > self.config.threshold
        else:
            span_predictions = None

        return UniRelOutput(
            loss=loss,
            head_preds=head_predictions,
            tail_preds=tail_predictions,
            span_preds=span_predictions,
        )
