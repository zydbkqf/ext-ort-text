--TEST--
POS: real bert-base-chinese-pos ckiplab tags decode single-char tags through the tokenizer + core ABI (local fixture, SKIP if absent)
--SKIPIF--
<?php
require __DIR__ . '/fixtures/real_fixture_helper.php';
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!rm_assets_present('pos_zh')) die('skip POS model fixture missing');
?>
--FILE--
<?php
require __DIR__ . '/fixtures/real_fixture_helper.php';
use OnnxRuntime\Session;
use OnnxRuntime\Text\Tokenizer;
use OnnxRuntime\Text\Pos;

$assets = rm_verify('pos_zh');
$cfg = json_decode(file_get_contents($assets['config']), true);
$labels = array_values($cfg['id2label']);
$labelSet = array_flip($labels);

$tok = new Tokenizer();
$tok->load(['tokenizer' => $assets['tokenizer']]);

$pos = new Pos();
$pos->load([
    'model' => $assets['model'],
    'session' => new Session($assets['model']),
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

// The model tokenizes per Chinese character, so this exercises single-char
// offsets and tags; it is not a claim about word-level Chinese POS quality.
$text = '我喜欢学习编程。';
$textLen = rm_utf16_length($text);
$run = fn() => $pos->tag([$text]);
$words = $run()[0];
$repeat = $run()[0];

$known = true;
$finite = true;
$inRange = true;
foreach ($words as $w) {
    if (!isset($labelSet[$w['tag']])) $known = false;
    if (!rm_probability($w['score'])) $finite = false;
    if ($w['start'] < 0 || $w['end'] > $textLen || $w['start'] >= $w['end']) $inRange = false;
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
    echo $w['text'], ' [', $w['start'], ',', $w['end'], '] ', $w['tag'], "\n";
}
echo 'known=', $known ? 'yes' : 'no', "\n";
echo 'finite=', $finite ? 'yes' : 'no', "\n";
echo 'inRange=', $inRange ? 'yes' : 'no', "\n";
echo 'repeatOk=', $repeatOk ? 'yes' : 'no', "\n";
?>
--EXPECT--
labels=60
我 [0,1] Nh
喜 [1,2] VK
欢 [2,3] VK
学 [3,4] VC
习 [4,5] VC
编 [5,6] Na
程 [6,7] Na
。 [7,8] PERIODCATEGORY
known=yes
finite=yes
inRange=yes
repeatOk=yes
