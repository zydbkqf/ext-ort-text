--TEST--
Tokenizer: config/load/input rejection paths map to documented error codes
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!file_exists(__DIR__ . '/fixtures/tiny_bpe_tokenizer.json')) die('skip fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Text\Tokenizer;

function code(\Throwable $x): string { return explode(':', $x->getMessage())[0]; }

try { (new Tokenizer())->load([]); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'no key: ', code($x), "\n"; }

try { (new Tokenizer())->load(['tokenizer' => __DIR__ . '/fixtures/does-not-exist.json']); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'missing: ', code($x), "\n"; }

$bad = tempnam(sys_get_temp_dir(), 'ortt_tok');
file_put_contents($bad, '{not json');
try { (new Tokenizer())->load(['tokenizer' => $bad]); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'bad json: ', code($x), "\n"; }
@unlink($bad);

$tok = new Tokenizer();
try { $tok->encode('hello'); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'encode before load: ', code($x), "\n"; }
try { $tok->decode([1, 2]); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'decode before load: ', code($x), "\n"; }

$tok->load(['tokenizer' => __DIR__ . '/fixtures/tiny_bpe_tokenizer.json']);
try { $tok->encode("\xff\xfe"); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'bad utf8: ', code($x), "\n"; }
try { $tok->decode(['x']); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'non-int: ', code($x), "\n"; }
try { $tok->decode([2147483648]); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'overflow: ', code($x), "\n"; }
try { $tok->encode(123); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'non-string: ', code($x), "\n"; }
?>
--EXPECT--
no key: CONFIG_INVALID
missing: ASSET_NOT_FOUND
bad json: MODEL_LOAD_FAILED
encode before load: NOT_LOADED
decode before load: NOT_LOADED
bad utf8: INVALID_UNICODE_INPUT
non-int: INVALID_INPUT
overflow: INPUT_TOO_LONG
non-string: INVALID_INPUT
