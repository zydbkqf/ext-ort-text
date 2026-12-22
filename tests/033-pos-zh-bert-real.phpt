--TEST--
POS: real bert-base-chinese-pos ckiplab tags decode word-level tags through the tokenizer + core ABI (local fixture, SKIP if absent)
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
$dir = __DIR__ . '/fixtures/real-backlog/pos_zh';
if (!file_exists($dir . '/model_quantized.onnx')) die('skip POS model fixture missing');
if (!file_exists($dir . '/config.json')) die('skip POS label config missing');
if (!file_exists($dir . '/tokenizer.json')) die('skip tokenizer fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Session;
use OnnxRuntime\Text\Tokenizer;
use OnnxRuntime\Text\Pos;

$dir = __DIR__ . '/fixtures/real-backlog/pos_zh';
$cfg = json_decode(file_get_contents($dir . '/config.json'), true);
$labels = array_values($cfg['id2label']);
$labelSet = array_flip($labels);

$tok = new Tokenizer();
$tok->load(['tokenizer' => $dir . '/tokenizer.json']);

$pos = new Pos();
$pos->load([
    'model' => $dir . '/model_quantized.onnx',
    'session' => new Session($dir . '/model_quantized.onnx'),
    'tokenizer' => $tok,
    'inputs' => [
        'inputIds' => 'input_ids',
        'attentionMask' => 'attention_mask',
        'typeIds' => 'token_type_ids',
    ],
    'outputs' => ['logits' => 'logits'],
    'id2label' => $labels,
    'tagset' => 'ud',
    'maxBatchSize' => 1,
    'padding' => ['tokenId' => 0],
]);

$text = '我喜欢学习编程。';
$run = fn() => $pos->tag([$text]);
$words = $run()[0];
$repeat = $run()[0];

$known = true;
$finite = true;
$inRange = true;
foreach ($words as $w) {
    if (!isset($labelSet[$w['tag']])) $known = false;
    if (!is_finite($w['score']) || $w['score'] <= 0.0 || $w['score'] > 1.0) $finite = false;
    if ($w['start'] < 0 || $w['end'] > strlen($text) || $w['start'] >= $w['end']) $inRange = false;
}
$repeatOk = count($repeat) === count($words);
if ($repeatOk) {
    foreach ($words as $i => $w) {
        if ($repeat[$i]['tag'] !== $w['tag'] || $repeat[$i]['text'] !== $w['text'] ||
            $repeat[$i]['start'] !== $w['start'] || $repeat[$i]['end'] !== $w['end']) {
            $repeatOk = false;
        }
    }
}

echo 'labels=', count($labels), "\n";
foreach ($words as $w) {
    echo $w['text'], ' [', $w['start'], ',', $w['end'], '] ', $w['tag'], ' ',
        number_format($w['score'], 4, '.', ''), "\n";
}
echo 'known=', $known ? 'yes' : 'no', "\n";
echo 'finite=', $finite ? 'yes' : 'no', "\n";
echo 'inRange=', $inRange ? 'yes' : 'no', "\n";
echo 'repeatOk=', $repeatOk ? 'yes' : 'no', "\n";
?>
--EXPECT--
labels=60
我 [0,1] Nh 1.0000
喜 [1,2] VK 1.0000
欢 [2,3] VK 0.7995
学 [3,4] VC 1.0000
习 [4,5] VC 1.0000
编 [5,6] Na 0.9999
程 [6,7] Na 0.9939
。 [7,8] PERIODCATEGORY 1.0000
known=yes
finite=yes
inRange=yes
repeatOk=yes
