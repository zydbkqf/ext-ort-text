--TEST--
External shells: hunspell / fastText / cppjieba validate config paths and degrade to FEATURE_UNAVAILABLE
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
?>
--FILE--
<?php
use OnnxRuntime\Text\SpellChecker;
use OnnxRuntime\Text\LanguageDetector;
use OnnxRuntime\Text\CjkSegmenter;

function code(\Throwable $x): string { return explode(':', $x->getMessage())[0]; }
$absDic = sys_get_temp_dir() . '/ortt_shell.dic';
$absAff = sys_get_temp_dir() . '/ortt_shell.aff';
$absFtz = sys_get_temp_dir() . '/ortt_shell.ftz';
$absDict = sys_get_temp_dir() . '/ortt_shell.dict';
$absHmm = sys_get_temp_dir() . '/ortt_shell.hmm';

// SpellChecker (hunspell)
try { (new SpellChecker())->load([]); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'spell no key: ', code($x), "\n"; }

try { (new SpellChecker())->load(['dic' => './rel.dic', 'aff' => $absAff]); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'spell relative: ', code($x), "\n"; }

try { (new SpellChecker())->load(['dic' => $absDic, 'aff' => $absAff]); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'spell unavailable: ', code($x), "\n"; }

$spell = new SpellChecker();
try { $spell->check('word'); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'spell before load: ', code($x), "\n"; }

// LanguageDetector (fastText)
try { (new LanguageDetector())->load([]); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'lid no key: ', code($x), "\n"; }

try { (new LanguageDetector())->load(['model' => './rel.ftz']); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'lid relative: ', code($x), "\n"; }

try { (new LanguageDetector())->load(['model' => $absFtz]); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'lid unavailable: ', code($x), "\n"; }

$lid = new LanguageDetector();
try { $lid->detect('text'); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'lid before load: ', code($x), "\n"; }

// CjkSegmenter (cppjieba)
try { (new CjkSegmenter())->load([]); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'cjk no key: ', code($x), "\n"; }

try { (new CjkSegmenter())->load(['dict' => $absDict, 'hmm' => './rel.hmm']); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'cjk relative: ', code($x), "\n"; }

try { (new CjkSegmenter())->load(['dict' => $absDict, 'hmm' => $absHmm]); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'cjk unavailable: ', code($x), "\n"; }

$cjk = new CjkSegmenter();
try { $cjk->segment('中文分词'); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'cjk before load: ', code($x), "\n"; }
?>
--EXPECT--
spell no key: CONFIG_INVALID
spell relative: CONFIG_INVALID
spell unavailable: FEATURE_UNAVAILABLE
spell before load: NOT_LOADED
lid no key: CONFIG_INVALID
lid relative: CONFIG_INVALID
lid unavailable: FEATURE_UNAVAILABLE
lid before load: NOT_LOADED
cjk no key: CONFIG_INVALID
cjk relative: CONFIG_INVALID
cjk unavailable: FEATURE_UNAVAILABLE
cjk before load: NOT_LOADED
