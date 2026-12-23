--TEST--
Task-head fixtures: classifier / binary / rerank softmax1 / NER / POS / NLI decode paths and load-time output rejection
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
foreach (['text_cls', 'text_cls_binary', 'text_rerank_pair', 'text_nli', 'text_ner', 'text_pos', 'text_contract'] as $f) {
    if (!file_exists(__DIR__ . "/fixtures/$f.onnx")) die("skip $f fixture missing");
}
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Text\Classifier;
use OnnxRuntime\Text\Reranker;
use OnnxRuntime\Text\Ner;
use OnnxRuntime\Text\Pos;
use OnnxRuntime\Text\SemanticMatcher;
use OnnxRuntime\Text\GrammarChecker;

function rejects(object $model, array $config): string {
    try {
        $model->load($config);
        return 'NO-THROW';
    } catch (\OnnxRuntime\Text\TextException $t) {
        return explode(':', $t->getMessage())[0];
    }
}

$base = __DIR__ . '/fixtures/';

// 1. Multi-class classifier head [batch, 3]: softmax, top label and full list.
$cls = new Classifier();
$cls->load([
    'model' => '/tmp/x.onnx', 'session' => new Session($base . 'text_cls.onnx'),
    'inputs' => ['inputIds' => 'input_ids'], 'outputs' => ['logits' => 'logits'],
    'id2label' => ['a', 'b', 'c'], 'activation' => 'softmax',
]);
$clsRows = $cls->classifyIds(['ids' => [[3, 3, 3]]], ['all' => true]);
echo 'cls rows=', count($clsRows), ' top=', $clsRows[0]['labels'][0]['label'],
     ' n=', count($clsRows[0]['labels']), ' prob=', (int)$clsRows[0]['isProbability'], "\n";

// 2. Single-logit binary head [batch, 1]: one logit, sigmoid maps to the single
//    positive-class label; a zero logit sits on the 0.5 decision boundary.
$bin = new Classifier();
$bin->load([
    'model' => '/tmp/x.onnx', 'session' => new Session($base . 'text_cls_binary.onnx'),
    'inputs' => ['inputIds' => 'input_ids'], 'outputs' => ['logits' => 'logits'],
    'id2label' => ['positive'], 'activation' => 'sigmoid',
]);
$binRows = $bin->classifyIds(['ids' => [[1, 2, 3], [0, 0, 0]]], ['all' => true]);
$binHigh = $binRows[0]['labels'][0];
$binMid = $binRows[1]['labels'][0];
echo 'binary rows=', count($binRows), ' map=', $binHigh['id'], ':', $binHigh['label'],
     ' high=', round($binHigh['score'], 2), ' mid=', round($binMid['score'], 2), "\n";

// 3. Two-class reranker head [batch, 2]: softmax1 positive class, real ordering.
$rer = new Reranker();
$rer->load([
    'model' => '/tmp/x.onnx', 'session' => new Session($base . 'text_rerank_pair.onnx'),
    'inputs' => ['inputIds' => 'input_ids'], 'outputs' => ['logits' => 'logits'],
    'scoreMode' => 'softmax1',
]);
$rerRows = $rer->rerankIds(['ids' => [[0, 0], [2, 2]]]);
$order = implode(',', array_map(fn($r) => $r['index'], $rerRows));
echo 'rerank n=', count($rerRows), ' prob=', (int)$rerRows[0]['isProbability'], ' order=', $order, "\n";

// 4. NER token-classification head [batch, sequence, 2]: word-level entities,
//    the large final token favours column 0 (O) over the first word's PER.
$ner = new Ner();
$ner->load([
    'model' => '/tmp/x.onnx', 'session' => new Session($base . 'text_ner.onnx'),
    'inputs' => ['inputIds' => 'input_ids'], 'outputs' => ['logits' => 'logits'],
    'id2label' => ['O', 'PER'], 'labelScheme' => 'bio',
]);
$nerRows = $ner->extractEntitiesIds([
    'ids' => [[1, 2, 9]], 'wordIds' => [[0, 0, 1]], 'texts' => ['ab'],
    'offsets' => [[[0, 1], [0, 1], [1, 2]]],
]);
$nerLabels = implode(',', array_map(fn($e) => $e['label'], $nerRows[0]));
echo 'ner rows=', count($nerRows), ' entities=', count($nerRows[0]), ' labels=', $nerLabels, "\n";

// 5. POS token-classification head [batch, sequence, 3]: word-level tags switch.
$pos = new Pos();
$pos->load([
    'model' => '/tmp/x.onnx', 'session' => new Session($base . 'text_pos.onnx'),
    'inputs' => ['inputIds' => 'input_ids'], 'outputs' => ['logits' => 'logits'],
    'id2label' => ['a', 'b', 'c'],
]);
$posRows = $pos->tagIds([
    'ids' => [[1, 1, 9]], 'wordIds' => [[0, 0, 1]], 'texts' => ['ab'],
    'offsets' => [[[0, 1], [0, 1], [1, 2]]],
]);
$posTags = implode(',', array_map(fn($w) => $w['tag'], $posRows[0]));
echo 'pos rows=', count($posRows), ' words=', count($posRows[0]), ' tags=', $posTags, "\n";

// 6. NLI matcher head [batch, 3]: an asymmetric pair where the forward row
//    entails strongly and the backward row weakly. `forward` keeps the forward
//    entailment; `both` takes the weaker backward entailment, so the two
//    directions resolve to different decisions.
$nliFwd = new SemanticMatcher();
$nliFwd->load([
    'model' => '/tmp/x.onnx', 'session' => new Session($base . 'text_nli.onnx'),
    'inputs' => ['inputIds' => 'input_ids'], 'outputs' => ['logits' => 'logits'],
    'id2label' => ['entailment', 'neutral', 'contradiction'],
    'references' => ['initial reference'], 'matchDirection' => 'forward',
    'maxBatchSize' => 2,
]);
$fwd = $nliFwd->matchIds(['ids' => [[3, 3, 3], [1, 1, 1]]]);
echo 'nli forward label=', $fwd['label'], ' score=', round($fwd['score'], 2),
     ' best=', $fwd['bestReferenceIndex'], "\n";

$nliBoth = new SemanticMatcher();
$nliBoth->load([
    'model' => '/tmp/x.onnx', 'session' => new Session($base . 'text_nli.onnx'),
    'inputs' => ['inputIds' => 'input_ids'], 'outputs' => ['logits' => 'logits'],
    'id2label' => ['entailment', 'neutral', 'contradiction'],
    'references' => ['initial reference'], 'matchDirection' => 'both',
    'maxBatchSize' => 2,
]);
$both = $nliBoth->matchIds(['ids' => [[3, 3, 3], [1, 1, 1]]]);
echo 'nli both label=', $both['label'], ' score=', round($both['score'], 2),
     ' best=', $both['bestReferenceIndex'], "\n";

// 7. GrammarChecker reuses the 2D classification head; one top label per row.
$gram = new GrammarChecker();
$gram->load([
    'model' => '/tmp/x.onnx', 'session' => new Session($base . 'text_cls.onnx'),
    'inputs' => ['inputIds' => 'input_ids'], 'outputs' => ['logits' => 'logits'],
    'id2label' => ['a', 'b', 'c'], 'activation' => 'softmax',
]);
$gramRows = $gram->checkIds(['ids' => [[1, 2, 3]]]);
echo 'grammar rows=', count($gramRows), ' top=', $gramRows[0]['labels'][0]['label'], "\n";

// --- Load-time output contract rejection -----------------------------------

// Head output name does not exist on the model.
echo 'missing output: ', rejects(new Classifier(), [
    'model' => '/tmp/x.onnx', 'session' => new Session($base . 'text_cls.onnx'),
    'inputs' => ['inputIds' => 'input_ids'], 'outputs' => ['logits' => 'ghost'],
    'id2label' => ['a', 'b', 'c'],
]), "\n";

// NER expects a rank-3 head; a pooled rank-2 output is rejected.
echo 'rank mismatch: ', rejects(new Ner(), [
    'model' => '/tmp/x.onnx', 'session' => new Session($base . 'text_contract.onnx'),
    'inputs' => ['inputIds' => 'input_ids'], 'outputs' => ['logits' => 'pooler_output'],
    'id2label' => ['O', 'PER'],
]), "\n";

// id2label length must match the static class axis.
echo 'label length: ', rejects(new Classifier(), [
    'model' => '/tmp/x.onnx', 'session' => new Session($base . 'text_cls.onnx'),
    'inputs' => ['inputIds' => 'input_ids'], 'outputs' => ['logits' => 'logits'],
    'id2label' => ['a', 'b'],
]), "\n";

// A two-class rerank head must use softmax1; logit disagrees with the width.
echo 'rerank mode: ', rejects(new Reranker(), [
    'model' => '/tmp/x.onnx', 'session' => new Session($base . 'text_rerank_pair.onnx'),
    'inputs' => ['inputIds' => 'input_ids'], 'outputs' => ['logits' => 'logits'],
    'scoreMode' => 'logit',
]), "\n";

// NLI head must have three columns; a single-column head is rejected.
echo 'nli width: ', rejects(new SemanticMatcher(), [
    'model' => '/tmp/x.onnx', 'session' => new Session($base . 'text_cls_binary.onnx'),
    'inputs' => ['inputIds' => 'input_ids'], 'outputs' => ['logits' => 'logits'],
    'id2label' => ['entailment', 'neutral', 'contradiction'],
    'references' => ['reference'],
    'maxBatchSize' => 2,
]), "\n";

// A single-class head must use sigmoid; softmax on one logit is rejected.
echo 'binary softmax: ', rejects(new Classifier(), [
    'model' => '/tmp/x.onnx', 'session' => new Session($base . 'text_cls_binary.onnx'),
    'inputs' => ['inputIds' => 'input_ids'], 'outputs' => ['logits' => 'logits'],
    'id2label' => ['positive'], 'activation' => 'softmax',
]), "\n";

// NER / POS must declare id2label to map class ids to labels.
echo 'ner no labels: ', rejects(new Ner(), [
    'model' => '/tmp/x.onnx', 'session' => new Session($base . 'text_ner.onnx'),
    'inputs' => ['inputIds' => 'input_ids'], 'outputs' => ['logits' => 'logits'],
]), "\n";
echo 'pos no labels: ', rejects(new Pos(), [
    'model' => '/tmp/x.onnx', 'session' => new Session($base . 'text_pos.onnx'),
    'inputs' => ['inputIds' => 'input_ids'], 'outputs' => ['logits' => 'logits'],
]), "\n";

// NLI must have exactly three unique labels.
echo 'nli four labels: ', rejects(new SemanticMatcher(), [
    'model' => '/tmp/x.onnx', 'session' => new Session($base . 'text_nli.onnx'),
    'inputs' => ['inputIds' => 'input_ids'], 'outputs' => ['logits' => 'logits'],
    'id2label' => ['entailment', 'neutral', 'contradiction', 'extra'],
    'references' => ['reference'],
    'maxBatchSize' => 2,
]), "\n";
echo 'nli dup labels: ', rejects(new SemanticMatcher(), [
    'model' => '/tmp/x.onnx', 'session' => new Session($base . 'text_nli.onnx'),
    'inputs' => ['inputIds' => 'input_ids'], 'outputs' => ['logits' => 'logits'],
    'id2label' => ['entailment', 'entailment', 'contradiction'],
    'references' => ['reference'],
    'maxBatchSize' => 2,
]), "\n";
?>
--EXPECT--
cls rows=1 top=a n=3 prob=1
binary rows=2 map=0:positive high=0.88 mid=0.5
rerank n=2 prob=1 order=0,1
ner rows=1 entities=1 labels=PER
pos rows=1 words=2 tags=b,a
nli forward label=partial score=0.67 best=0
nli both label=unrelated score=0.09 best=0
grammar rows=1 top=a
missing output: MODEL_CONTRACT_MISMATCH
rank mismatch: MODEL_CONTRACT_MISMATCH
label length: MODEL_CONTRACT_MISMATCH
rerank mode: MODEL_CONTRACT_MISMATCH
nli width: MODEL_CONTRACT_MISMATCH
binary softmax: MODEL_CONTRACT_MISMATCH
ner no labels: CONFIG_INVALID
pos no labels: CONFIG_INVALID
nli four labels: CONFIG_INVALID
nli dup labels: CONFIG_INVALID
