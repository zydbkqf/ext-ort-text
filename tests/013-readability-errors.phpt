--TEST--
ReadabilityAnalyzer: language/segmentation rejection paths and syllable dictionary override
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!file_exists(__DIR__ . '/fixtures/syllable_dict.txt')) die('skip fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Text\ReadabilityAnalyzer;

function code(\Throwable $t): string { return explode(':', $t->getMessage())[0]; }

try { (new ReadabilityAnalyzer())->load(["language" => "zh"]); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'zh: ', code($t), "\n"; }

try { (new ReadabilityAnalyzer())->load(["language" => "auto"]); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'auto: ', code($t), "\n"; }

try { (new ReadabilityAnalyzer())->load(["language" => "fr"]); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'bad language: ', code($t), "\n"; }

try { (new ReadabilityAnalyzer())->load(["language" => "en", "wordSegmentation" => "jieba"]); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'jieba: ', code($t), "\n"; }

$r = new ReadabilityAnalyzer();
$r->load(["language" => "en"]);
try { $r->analyze("   "); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'empty: ', code($t), "\n"; }
try { $r->analyze("\xff\xfe"); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'bad utf8: ', code($t), "\n"; }

$d = new ReadabilityAnalyzer();
$d->load(["language" => "en", "syllableDictionary" => __DIR__ . '/fixtures/syllable_dict.txt']);
$rep = $d->analyze("dog");
echo "dict syllables=", $rep['metrics']['syllableCount']['value'], "\n";

$bad = tempnam(sys_get_temp_dir(), 'ortt_syl');
file_put_contents($bad, "dog\t99999999999999999999\n");
try { (new ReadabilityAnalyzer())->load(["language" => "en", "syllableDictionary" => $bad]); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'bad syllable count: ', code($t), "\n"; }
@unlink($bad);
?>
--EXPECT--
zh: LANGUAGE_UNAVAILABLE
auto: LANGUAGE_UNAVAILABLE
bad language: CONFIG_INVALID
jieba: FEATURE_UNAVAILABLE
empty: EMPTY_TEXT
bad utf8: INVALID_UNICODE_INPUT
dict syllables=3
bad syllable count: MODEL_LOAD_FAILED
