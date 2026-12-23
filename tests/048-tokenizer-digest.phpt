--TEST--
Tokenizer: optional expectedDigest is verified at load time (match, case-insensitive, mismatch, type)
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!file_exists(__DIR__ . '/fixtures/tiny_bpe_tokenizer.json')) die('skip fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Text\Tokenizer;

function code(\Throwable $x): string { return explode(':', $x->getMessage())[0]; }

$path = __DIR__ . '/fixtures/tiny_bpe_tokenizer.json';
$digest = hash_file('sha256', $path);

$ok = new Tokenizer();
$ok->load(['tokenizer' => $path, 'expectedDigest' => $digest]);
echo 'lowercase=', $ok->isLoaded() ? '1' : '0', "\n";

$upper = new Tokenizer();
$upper->load(['tokenizer' => $path, 'expectedDigest' => strtoupper($digest)]);
echo 'uppercase=', $upper->isLoaded() ? '1' : '0', "\n";

$mismatch = false;
try {
    (new Tokenizer())->load(['tokenizer' => $path, 'expectedDigest' => str_repeat('0', 64)]);
} catch (\OnnxRuntime\Text\TextException $x) {
    $mismatch = code($x) === 'ASSET_INTEGRITY_MISMATCH';
}
echo 'mismatch=', $mismatch ? 'yes' : 'no', "\n";

$notString = false;
try {
    (new Tokenizer())->load(['tokenizer' => $path, 'expectedDigest' => [1]]);
} catch (\OnnxRuntime\Text\TextException $x) {
    $notString = code($x) === 'CONFIG_INVALID';
}
echo 'notString=', $notString ? 'yes' : 'no', "\n";
?>
--EXPECT--
lowercase=1
uppercase=1
mismatch=yes
notString=yes
