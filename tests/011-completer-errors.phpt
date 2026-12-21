--TEST--
Completer: config/asset/input rejection paths map to the documented error codes
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!file_exists(__DIR__ . '/fixtures/completer_dict.txt')) die('skip fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Text\Completer;

function code(\Throwable $t): string { return explode(':', $t->getMessage())[0]; }

try { (new Completer())->load([]); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'no dict: ', code($t), "\n"; }

try { (new Completer())->load(["dictionary" => __DIR__ . '/fixtures/does-not-exist.txt']); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'missing file: ', code($t), "\n"; }

try { (new Completer())->load(["dictionary" => "./fixtures/completer_dict.txt"]); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'relative path: ', code($t), "\n"; }

try { (new Completer())->load(["dictionary" => ["path" => "./fixtures/completer_dict.txt", "base" => "absolute"]]); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'relative map path: ', code($t), "\n"; }

$bad = tempnam(sys_get_temp_dir(), 'ortt_bad_freq');
file_put_contents($bad, "hello 1.2.3\n");
try { (new Completer())->load(["dictionary" => $bad]); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'malformed frequency: ', code($t), "\n"; }
@unlink($bad);

try { (new Completer())->load(["dictionary" => __DIR__ . '/fixtures/completer_dict.txt', "scorer" => "ngram"]); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'ngram scorer: ', code($t), "\n"; }

try { (new Completer())->load(["dictionary" => __DIR__ . '/fixtures/completer_dict.txt', "ngram" => ["model" => "/x"]]); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'ngram field on frequency: ', code($t), "\n"; }

$c = new Completer();
try { $c->complete("app"); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'complete before load: ', code($t), "\n"; }

$c->load(["dictionary" => __DIR__ . '/fixtures/completer_dict.txt']);
try { $c->complete("\xff\xfe"); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'bad utf8: ', code($t), "\n"; }
try { $c->complete("app", ["limit" => -1]); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'negative limit: ', code($t), "\n"; }
try { $c->complete("app", ["context" => "xyz"]); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'context on frequency: ', code($t), "\n"; }

$empty = tempnam(sys_get_temp_dir(), 'ortt_empty_dict');
file_put_contents($empty, '');
try { (new Completer())->load(["dictionary" => $empty]); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'empty dict: ', code($t), "\n"; }
@unlink($empty);
?>
--EXPECT--
no dict: CONFIG_INVALID
missing file: ASSET_NOT_FOUND
relative path: CONFIG_INVALID
relative map path: CONFIG_INVALID
malformed frequency: MODEL_LOAD_FAILED
ngram scorer: FEATURE_UNAVAILABLE
ngram field on frequency: CONFIG_INVALID
complete before load: NOT_LOADED
bad utf8: INVALID_UNICODE_INPUT
negative limit: CONFIG_INVALID
context on frequency: CONFIG_INVALID
empty dict: MODEL_LOAD_FAILED
