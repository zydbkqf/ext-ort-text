--TEST--
Inflector: language/table/input rejection paths map to documented error codes
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!file_exists(__DIR__ . '/fixtures/paradigm.bin')) die('skip fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Text\Inflector;

function code(\Throwable $t): string { return explode(':', $t->getMessage())[0]; }
$fixture = __DIR__ . '/fixtures/paradigm.bin';

try { (new Inflector())->load(['language' => 'en']); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'no paradigm: ', code($t), "\n"; }

try { (new Inflector())->load(['language' => 'zh', 'paradigm' => $fixture]); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'zh: ', code($t), "\n"; }

try { (new Inflector())->load(['language' => 'fr', 'paradigm' => $fixture]); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'fr: ', code($t), "\n"; }

try { (new Inflector())->load(['language' => 'en', 'paradigm' => __DIR__ . '/fixtures/does-not-exist.bin']); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'missing file: ', code($t), "\n"; }

function tempTable(string $body): string {
    $path = tempnam(sys_get_temp_dir(), 'ortt_inf');
    file_put_contents($path, $body);
    return $path;
}

$badMagic = tempTable("XXXX" . str_repeat("\x00", 20));
try { (new Inflector())->load(['language' => 'en', 'paradigm' => $badMagic]); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'bad magic: ', code($t), "\n"; }
@unlink($badMagic);

$truncated = tempTable("NPD1" . pack("II", 3, 100) . "go");
try { (new Inflector())->load(['language' => 'en', 'paradigm' => $truncated]); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'truncated: ', code($t), "\n"; }
@unlink($truncated);

$i = new Inflector();
try { $i->analyze('went'); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'analyze before load: ', code($t), "\n"; }
try { $i->generate('walk', ['Number' => 'Plur']); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'generate before load: ', code($t), "\n"; }

$i->load(['language' => 'en', 'paradigm' => $fixture]);

try { $i->analyze("\xff\xfe"); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'bad text utf8: ', code($t), "\n"; }
try { $i->generate("\xff\xfe", ['Number' => 'Plur']); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'bad lemma utf8: ', code($t), "\n"; }
try { $i->generate('run2', ['Number' => 'Plur']); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'digit lemma: ', code($t), "\n"; }
try { $i->paradigm('run2'); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'digit paradigm: ', code($t), "\n"; }
try { $i->generate('beautiful', ['Degree' => 'Cmp']); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'adjective outside table: ', code($t), "\n"; }
try { $i->generate('walk', ['Xxx' => 'Yyy']); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'unknown feature: ', code($t), "\n"; }
try { $i->generate('walk', []); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'empty features: ', code($t), "\n"; }
try { $i->generate('walk', ['Number' => 'Plur', 'Tense' => 'Pres']); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'extra feature: ', code($t), "\n"; }
try { $i->generate('walk', ['VerbForm' => 'Fin']); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'incomplete set: ', code($t), "\n"; }
try { $i->generate('walk', ['Number' => 'Plur', 'VerbForm' => 'Inf']); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'mixed slots: ', code($t), "\n"; }
try { $i->generate('beautiful', ['Degree' => 'Sup']); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'superlative outside table: ', code($t), "\n"; }
?>
--EXPECT--
no paradigm: CONFIG_INVALID
zh: LANGUAGE_UNAVAILABLE
fr: LANGUAGE_UNAVAILABLE
missing file: ASSET_NOT_FOUND
bad magic: CONFIG_INVALID
truncated: CONFIG_INVALID
analyze before load: NOT_LOADED
generate before load: NOT_LOADED
bad text utf8: INVALID_UNICODE_INPUT
bad lemma utf8: INVALID_UNICODE_INPUT
digit lemma: CONFIG_INVALID
digit paradigm: CONFIG_INVALID
adjective outside table: FEATURE_UNAVAILABLE
unknown feature: FEATURE_UNAVAILABLE
empty features: FEATURE_UNAVAILABLE
extra feature: FEATURE_UNAVAILABLE
incomplete set: FEATURE_UNAVAILABLE
mixed slots: FEATURE_UNAVAILABLE
superlative outside table: FEATURE_UNAVAILABLE
