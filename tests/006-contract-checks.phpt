--TEST--
Load-time contract: task/field combinations that do not belong together are rejected
--SKIPIF--
<?php if (!extension_loaded('ort_text')) die('skip ort_text not loaded'); ?>
--FILE--
<?php
use OnnxRuntime\Text\Encoder;
use OnnxRuntime\Text\Classifier;
use OnnxRuntime\Text\Ner;
use OnnxRuntime\Text\Reranker;
use OnnxRuntime\Text\SemanticMatcher;
use OnnxRuntime\Text\GrammarChecker;
use OnnxRuntime\Text\DependencyParser;

function rejects(object $model, array $config): string {
    try {
        $model->load($config);
        return "NO-THROW";
    } catch (\OnnxRuntime\Text\TextException $t) {
        return explode(':', $t->getMessage())[0];
    }
}

$inputs = ["inputIds" => "input_ids"];

// scoreMode belongs to rerank only.
echo "classifier scoreMode: ", rejects(new Classifier(), [
    "model" => "/tmp/x.onnx", "inputs" => $inputs,
    "outputs" => ["logits" => "logits"], "scoreMode" => "logit",
]), "\n";

// token/pooled embeddings belong to embedding only.
echo "ner tokenEmbeddings: ", rejects(new Ner(), [
    "model" => "/tmp/x.onnx", "inputs" => $inputs,
    "outputs" => ["logits" => "logits", "tokenEmbeddings" => "token"],
]), "\n";

// rerank needs an explicit scoreMode.
echo "reranker no scoreMode: ", rejects(new Reranker(), [
    "model" => "/tmp/x.onnx", "inputs" => $inputs,
    "outputs" => ["logits" => "logits"],
]), "\n";

// NLI id2label must resolve entailment/neutral/contradiction by name.
echo "nli missing columns: ", rejects(new SemanticMatcher(), [
    "model" => "/tmp/x.onnx", "inputs" => $inputs,
    "outputs" => ["logits" => "logits"],
    "id2label" => ["entailment", "contradiction"],
]), "\n";

// embedding needs a token or pooled output.
echo "embedding no output: ", rejects(new Encoder(), [
    "model" => "/tmp/x.onnx", "inputs" => $inputs,
]), "\n";

// pooled-only model must declare pooling none.
echo "pooled-only pooling mean: ", rejects(new Encoder(), [
    "model" => "/tmp/x.onnx", "inputs" => $inputs,
    "outputs" => ["pooledEmbedding" => "pooler_output"], "pooling" => "mean",
]), "\n";

// grammar head needs its label table.
echo "grammar no id2label: ", rejects(new GrammarChecker(), [
    "model" => "/tmp/x.onnx", "inputs" => $inputs,
    "outputs" => ["logits" => "logits"],
]), "\n";

// parser needs its relation label table.
echo "parser no deprel: ", rejects(new DependencyParser(), [
    "model" => "/tmp/x.onnx", "inputs" => ["inputIds" => "subwords"],
    "labels" => ["upos" => ["NOUN"]], "maxTokens" => 128,
]), "\n";

// parser feeds subwords only; an attention mask is not part of its contract.
echo "parser with mask: ", rejects(new DependencyParser(), [
    "model" => "/tmp/x.onnx",
    "inputs" => ["inputIds" => "subwords", "attentionMask" => "attention_mask"],
    "labels" => ["deprel" => ["root"], "upos" => ["NOUN"]], "maxTokens" => 128,
]), "\n";

// parser needs an explicit per-sentence word cap.
echo "parser no maxTokens: ", rejects(new DependencyParser(), [
    "model" => "/tmp/x.onnx", "inputs" => ["inputIds" => "subwords"],
    "labels" => ["deprel" => ["root"], "upos" => ["NOUN"]],
]), "\n";
?>
--EXPECT--
classifier scoreMode: CONFIG_INVALID
ner tokenEmbeddings: CONFIG_INVALID
reranker no scoreMode: CONFIG_INVALID
nli missing columns: CONFIG_INVALID
embedding no output: CONFIG_INVALID
pooled-only pooling mean: CONFIG_INVALID
grammar no id2label: CONFIG_INVALID
parser no deprel: CONFIG_INVALID
parser with mask: CONFIG_INVALID
parser no maxTokens: CONFIG_INVALID
