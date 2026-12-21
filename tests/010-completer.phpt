--TEST--
Completer: frequency trie prefix ranking, max-frequency normalisation, limit truncation
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!file_exists(__DIR__ . '/fixtures/completer_dict.txt')) die('skip fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Text\Completer;

$c = new Completer();
$c->load(["dictionary" => __DIR__ . '/fixtures/completer_dict.txt']);
echo "loaded=", $c->isLoaded() ? "1" : "0", "\n";

echo "prefix=app\n";
foreach ($c->complete("app") as $h) {
    echo $h['text'], ' ', round($h['score'], 3), "\n";
}

echo "limit=2\n";
foreach ($c->complete("app", ["limit" => 2]) as $h) {
    echo $h['text'], ' ', round($h['score'], 3), "\n";
}

echo "empty prefix\n";
foreach ($c->complete("") as $h) {
    echo $h['text'], ' ', round($h['score'], 3), "\n";
}

$c->unload();
echo "unloaded=", $c->isLoaded() ? "1" : "0", "\n";
?>
--EXPECT--
loaded=1
prefix=app
apple 1
app 0.6
application 0.4
apply 0.2
limit=2
apple 1
app 0.6
empty prefix
apple 1
banana 0.8
app 0.6
application 0.4
apply 0.2
unloaded=0
