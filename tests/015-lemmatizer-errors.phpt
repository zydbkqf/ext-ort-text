--TEST--
Lemmatizer: language/dictionary/input rejection paths map to documented error codes
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!file_exists(__DIR__ . '/fixtures/lemma_dict.txt')) die('skip fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Text\Lemmatizer;

function code(\Throwable $t): string { return explode(':', $t->getMessage())[0]; }

try { (new Lemmatizer())->load(['dictionary' => __DIR__ . '/fixtures/lemma_dict.txt']); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'no language: ', code($t), "\n"; }

try { (new Lemmatizer())->load(['language' => 'zh', 'dictionary' => __DIR__ . '/fixtures/lemma_dict.txt']); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'zh: ', code($t), "\n"; }

try { (new Lemmatizer())->load(['language' => 'fr', 'dictionary' => __DIR__ . '/fixtures/lemma_dict.txt']); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'fr: ', code($t), "\n"; }

try { (new Lemmatizer())->load(['language' => 'en', 'dictionary' => __DIR__ . '/fixtures/does-not-exist.txt']); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'missing file: ', code($t), "\n"; }

function tempDict(string $body): string {
    $path = tempnam(sys_get_temp_dir(), 'ortt_lemma');
    file_put_contents($path, $body);
    return $path;
}

$dup = tempDict("went\tgo\nwent\tgo2\n");
try { (new Lemmatizer())->load(['language' => 'en', 'dictionary' => $dup]); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'duplicate: ', code($t), "\n"; }
@unlink($dup);

$badLine = tempDict("went go\n");
try { (new Lemmatizer())->load(['language' => 'en', 'dictionary' => $badLine]); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'bad line: ', code($t), "\n"; }
@unlink($badLine);

$badUtf8 = tempDict("bad\xff\xfe\tgo\n");
try { (new Lemmatizer())->load(['language' => 'en', 'dictionary' => $badUtf8]); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'bad dict utf8: ', code($t), "\n"; }
@unlink($badUtf8);

$l = new Lemmatizer();
try { $l->lemmatize('hello'); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'before load: ', code($t), "\n"; }

$l->load(['language' => 'en', 'dictionary' => __DIR__ . '/fixtures/lemma_dict.txt']);
try { $l->lemmatize("\xff\xfe"); }
catch (\OnnxRuntime\Text\TextException $t) { echo 'bad text utf8: ', code($t), "\n"; }
?>
--EXPECT--
no language: CONFIG_INVALID
zh: LANGUAGE_UNAVAILABLE
fr: LANGUAGE_UNAVAILABLE
missing file: ASSET_NOT_FOUND
duplicate: MODEL_LOAD_FAILED
bad line: MODEL_LOAD_FAILED
bad dict utf8: MODEL_LOAD_FAILED
before load: NOT_LOADED
bad text utf8: INVALID_UNICODE_INPUT
