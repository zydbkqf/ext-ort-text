--TEST--
Tokenizer: load tokenizer.json -> encode -> decode round trip and vocab size
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!file_exists(__DIR__ . '/fixtures/tiny_bpe_tokenizer.json')) die('skip fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Text\Tokenizer;

$t = new Tokenizer();
$t->load(['tokenizer' => __DIR__ . '/fixtures/tiny_bpe_tokenizer.json']);
echo 'loaded=', $t->isLoaded() ? '1' : '0', "\n";
echo 'vocab=', $t->vocabSize(), "\n";

$r = $t->encode('hello world', ['addSpecialTokens' => true]);
echo 'ids=', json_encode($r['ids']), "\n";
echo 'tokens=', json_encode($r['tokens']), "\n";
echo 'offsets=', json_encode($r['offsets']), "\n";
echo 'wordIds=', json_encode($r['wordIds']), "\n";
echo 'specialMask=', json_encode($r['specialMask']), "\n";

$d = $t->decode($r['ids'], ['skipSpecialTokens' => true]);
echo 'decode=', json_encode($d), "\n";

$t->unload();
echo 'unloaded=', $t->isLoaded() ? '1' : '0', "\n";
var_export($t->vocabSize());
?>
--EXPECT--
loaded=1
vocab=320
ids=[76,73,303,309]
tokens=["h","e","llo","\u0120world"]
offsets=[{"start":0,"end":1},{"start":1,"end":2},{"start":2,"end":5},{"start":5,"end":11}]
wordIds=[0,0,0,1]
specialMask=[false,false,false,false]
decode="hello world"
unloaded=0
NULL
