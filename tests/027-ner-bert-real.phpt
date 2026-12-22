--TEST--
NER: real bert-base-NER quantized weights decode word-level entities through the tokenizer + core ABI (local fixture, SKIP if absent)
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
$dir = __DIR__ . '/fixtures/real-backlog/bert_ner';
if (!file_exists($dir . '/onnx_model_quantized.onnx')) die('skip NER model fixture missing');
if (!file_exists($dir . '/config.json')) die('skip NER label config missing');
if (!file_exists(__DIR__ . '/fixtures/bert_ner/tokenizer.json')) die('skip tokenizer fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Text\Tokenizer;
use OnnxRuntime\Text\Ner;

$dir = __DIR__ . '/fixtures/real-backlog/bert_ner';
$cfg = json_decode(file_get_contents($dir . '/config.json'), true);
$labels = array_values($cfg['id2label']);
// The decoder strips the B-/I- BIO prefix, so the entity label is the type.
$typeSet = [];
foreach ($labels as $label) {
    $dash = strpos($label, '-');
    $type = $dash === false ? $label : substr($label, $dash + 1);
    $typeSet[$type] = true;
}

$tok = new Tokenizer();
$tok->load(['tokenizer' => __DIR__ . '/fixtures/bert_ner/tokenizer.json']);

$ner = new Ner();
$ner->load([
    'model' => $dir . '/onnx_model_quantized.onnx',
    'session' => new Session($dir . '/onnx_model_quantized.onnx'),
    'tokenizer' => $tok,
    'inputs' => [
        'inputIds' => 'input_ids',
        'attentionMask' => 'attention_mask',
        'typeIds' => 'token_type_ids',
    ],
    'outputs' => ['logits' => 'logits'],
    'id2label' => $labels,
    'labelScheme' => 'bio',
    'aggregation' => 'simple',
    'padding' => ['tokenId' => 0],
]);

$text = 'John Smith works at Apple in London.';
$run = function () use ($ner, $text) { return $ner->extractEntities([$text]); };
$entities = $run()[0];
$repeat = $run()[0];

$known = true;
$finite = true;
$inRange = true;
foreach ($entities as $e) {
    if (!isset($typeSet[$e['label']])) $known = false;
    if (!is_finite($e['score']) || $e['score'] <= 0.0 || $e['score'] > 1.0) $finite = false;
    if ($e['start'] < 0 || $e['end'] > strlen($text) || $e['start'] >= $e['end']) $inRange = false;
}

$repeatOk = count($repeat) === count($entities);
if ($repeatOk) {
    foreach ($entities as $i => $e) {
        if ($repeat[$i]['label'] !== $e['label'] || $repeat[$i]['text'] !== $e['text'] ||
            $repeat[$i]['start'] !== $e['start'] || $repeat[$i]['end'] !== $e['end']) {
            $repeatOk = false;
        }
    }
}

echo 'labels=', count($labels), "\n";
echo 'entities=', count($entities), "\n";
foreach ($entities as $e) {
    echo 'entity=', $e['label'], ':', $e['text'], ' [', $e['start'], ',', $e['end'], '] ',
         'score=', number_format($e['score'], 4, '.', ''), "\n";
}
echo 'known=', $known ? 'yes' : 'no', "\n";
echo 'finite=', $finite ? 'yes' : 'no', "\n";
echo 'inRange=', $inRange ? 'yes' : 'no', "\n";
echo 'repeatOk=', $repeatOk ? 'yes' : 'no', "\n";
?>
--EXPECT--
labels=9
entities=3
entity=PER:John Smith [0,10] score=0.9995
entity=ORG:Apple [20,25] score=0.9981
entity=LOC:London [29,35] score=0.9991
known=yes
finite=yes
inRange=yes
repeatOk=yes
