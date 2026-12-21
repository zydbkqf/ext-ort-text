--TEST--
External shells: fastText/cppjieba validate config paths; hunspell degrades to FEATURE_UNAVAILABLE (shell-only build)
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (defined('ORT_TEXT_WITH_HUNSPELL') && ORT_TEXT_WITH_HUNSPELL) die('skip hunspell compiled in; covered by 025-hunspell.phpt');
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

// SpellChecker (hunspell, shell-only build; compiled-in path is 025-hunspell.phpt)
try { (new SpellChecker())->load([]); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'spell no key: ', code($x), "\n"; }

try { (new SpellChecker())->load(['dic' => './rel.dic', 'aff' => $absAff]); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'spell relative: ', code($x), "\n"; }

try { (new SpellChecker())->load(['dic' => $absDic, 'aff' => $absAff]); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'spell unavailable: ', code($x), "\n"; }

try { (new SpellChecker())->load(['dictionaries' => [
    ['dic' => $absDic, 'aff' => $absAff],
    ['dic' => $absDic, 'aff' => $absAff],
]]); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'spell extra aff: ', code($x), "\n"; }

try { (new SpellChecker())->load(['dictionaries' => [
    ['dic' => $absDic, 'aff' => $absAff],
    ['aff' => $absAff],
]]); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'spell extra no dic: ', code($x), "\n"; }

try { (new SpellChecker())->load(['dictionaries' => 'en_US']); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'spell dicts type: ', code($x), "\n"; }

$spell = new SpellChecker();
try { $spell->check('word'); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'spell before load: ', code($x), "\n"; }

// LanguageDetector (fastText, compiled in; model file external)
try { (new LanguageDetector())->load([]); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'lid no key: ', code($x), "\n"; }

try { (new LanguageDetector())->load(['model' => './rel.ftz']); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'lid relative: ', code($x), "\n"; }

try { (new LanguageDetector())->load(['model' => $absFtz]); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'lid missing file: ', code($x), "\n"; }

$lid = new LanguageDetector();
try { $lid->detect('text'); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'lid before load: ', code($x), "\n"; }

// CjkSegmenter (cppjieba, compiled in; dictionaries external)
try { (new CjkSegmenter())->load([]); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'cjk no key: ', code($x), "\n"; }

try { (new CjkSegmenter())->load(['dict' => $absDict, 'hmm' => './rel.hmm']); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'cjk relative: ', code($x), "\n"; }

try { (new CjkSegmenter())->load(['dict' => $absDict, 'hmm' => $absHmm]); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'cjk missing file: ', code($x), "\n"; }

$cjk = new CjkSegmenter();
try { $cjk->segment('中文分词'); }
catch (\OnnxRuntime\Text\TextException $x) { echo 'cjk before load: ', code($x), "\n"; }
?>
--EXPECT--
spell no key: CONFIG_INVALID
spell relative: CONFIG_INVALID
spell unavailable: FEATURE_UNAVAILABLE
spell extra aff: CONFIG_INVALID
spell extra no dic: CONFIG_INVALID
spell dicts type: CONFIG_INVALID
spell before load: NOT_LOADED
lid no key: CONFIG_INVALID
lid relative: CONFIG_INVALID
lid missing file: ASSET_NOT_FOUND
lid before load: NOT_LOADED
cjk no key: CONFIG_INVALID
cjk relative: CONFIG_INVALID
cjk missing file: MODEL_LOAD_FAILED
cjk before load: NOT_LOADED
