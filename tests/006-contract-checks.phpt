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
use OnnxRuntime\Text\Punctuator;
use OnnxRuntime\Text\Rewriter;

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

// punctuator needs the five frozen labels.
echo "punct no labels: ", rejects(new Punctuator(), [
    "model" => "/tmp/x.onnx", "inputs" => $inputs,
    "outputs" => ["logits" => "logits"], "labelMap" => [3, 4, 1, 0, 2],
]), "\n";

// punctuator needs a 5-class labelMap.
echo "punct map short: ", rejects(new Punctuator(), [
    "model" => "/tmp/x.onnx", "inputs" => $inputs,
    "labels" => ["none", "comma", "period", "question", "exclamation"], "labelMap" => [3, 0, 1],
]), "\n";

// labelMap entries must stay in the 0..4 contract range.
echo "punct map out of range: ", rejects(new Punctuator(), [
    "model" => "/tmp/x.onnx", "inputs" => $inputs,
    "labels" => ["none", "comma", "period", "question", "exclamation"], "labelMap" => [5, 0, 1, 0, 2],
]), "\n";

// punctuator takes no type ids.
echo "punct with typeIds: ", rejects(new Punctuator(), [
    "model" => "/tmp/x.onnx", "inputs" => ["inputIds" => "input_ids", "typeIds" => "token_type_ids"],
    "labels" => ["none", "comma", "period", "question", "exclamation"], "labelMap" => [3, 4, 1, 0, 2],
]), "\n";

// frozen labels must match by name and order, not only by count.
echo "punct labels mismatch: ", rejects(new Punctuator(), [
    "model" => "/tmp/x.onnx", "inputs" => $inputs,
    "labels" => ["x", "comma", "period", "question", "exclamation"], "labelMap" => [3, 4, 1, 0, 2],
]), "\n";

echo "punct labels order: ", rejects(new Punctuator(), [
    "model" => "/tmp/x.onnx", "inputs" => $inputs,
    "labels" => ["comma", "none", "period", "question", "exclamation"], "labelMap" => [3, 4, 1, 0, 2],
]), "\n";

// The 15-way compound head takes no labelMap; a map on the compound set is rejected.
$compoundLabels = ["OU", "OO", ".O", "!O", ",O", ".U", "!U", ",U",
                   ":O", ";O", ":U", "'O", "-O", "?O", "?U"];
echo "punct compound with map: ", rejects(new Punctuator(), [
    "model" => "/tmp/x.onnx", "inputs" => $inputs,
    "labels" => $compoundLabels, "labelMap" => [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
]), "\n";

// A label set that matches neither the five frozen tags nor the 15 compound tags is rejected.
echo "punct labels unknown: ", rejects(new Punctuator(), [
    "model" => "/tmp/x.onnx", "inputs" => $inputs,
    "labels" => ["A", "B"],
]), "\n";

// rewriter needs a declared vocabulary.
echo "rewriter no vocab: ", rejects(new Rewriter(), [
    "model" => "/tmp/x.onnx",
    "specialTokens" => ["decoderStart" => 0, "eos" => 1, "pad" => 0],
    "maxNewTokens" => 64,
]), "\n";

// rewriter needs its special-token ids.
echo "rewriter no specials: ", rejects(new Rewriter(), [
    "model" => "/tmp/x.onnx", "vocabSize" => 32128, "maxNewTokens" => 64,
]), "\n";

// decoderStart and eos cannot be the same id.
echo "rewriter start==eos: ", rejects(new Rewriter(), [
    "model" => "/tmp/x.onnx", "vocabSize" => 32128, "maxNewTokens" => 64,
    "specialTokens" => ["decoderStart" => 1, "eos" => 1, "pad" => 0],
]), "\n";

// a special id must stay inside the declared vocabulary.
echo "rewriter id out of vocab: ", rejects(new Rewriter(), [
    "model" => "/tmp/x.onnx", "vocabSize" => 8, "maxNewTokens" => 64,
    "specialTokens" => ["decoderStart" => 0, "eos" => 1, "pad" => 9],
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
punct no labels: CONFIG_INVALID
punct map short: CONFIG_INVALID
punct map out of range: CONFIG_INVALID
punct with typeIds: CONFIG_INVALID
punct labels mismatch: CONFIG_INVALID
punct labels order: CONFIG_INVALID
punct compound with map: CONFIG_INVALID
punct labels unknown: CONFIG_INVALID
rewriter no vocab: CONFIG_INVALID
rewriter no specials: CONFIG_INVALID
rewriter start==eos: CONFIG_INVALID
rewriter id out of vocab: CONFIG_INVALID
