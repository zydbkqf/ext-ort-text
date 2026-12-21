--TEST--
Hunspell backend: load a dictionary, spell a correct word returns empty; misspelled word returns suggestions
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!defined('ORT_TEXT_WITH_HUNSPELL') || !ORT_TEXT_WITH_HUNSPELL) die('skip hunspell backend not compiled in');
$dic = getenv('ORTT_HUNSPELL_DIC') ?: __DIR__ . '/fixtures/hunspell/en.dic';
$aff = getenv('ORTT_HUNSPELL_AFF') ?: __DIR__ . '/fixtures/hunspell/en.aff';
if (!is_file($dic) || !is_file($aff)) die('skip hunspell dictionary not provided');
?>
--FILE--
<?php
use OnnxRuntime\Text\SpellChecker;
$dic = getenv('ORTT_HUNSPELL_DIC') ?: __DIR__ . '/fixtures/hunspell/en.dic';
$aff = getenv('ORTT_HUNSPELL_AFF') ?: __DIR__ . '/fixtures/hunspell/en.aff';
$extraDic = sys_get_temp_dir() . '/ortt_hunspell_extra.dic';
file_put_contents($extraDic, "1\nzxyqwert\n");

$sp = new SpellChecker();
$sp->load(['dictionaries' => [
    ['dic' => $dic, 'aff' => $aff],
    ['dic' => $extraDic],
]]);

var_dump($sp->check('hello'));
var_dump($sp->check('zxyqwert'));

$bad = $sp->check('helo');
echo 'suggestions: ', count($bad), "\n";

// An unreadable extra dictionary rejects the whole load.
try {
    (new SpellChecker())->load(['dictionaries' => [
        ['dic' => $dic, 'aff' => $aff],
        ['dic' => sys_get_temp_dir() . '/ortt_hs_missing.dic'],
    ]]);
    echo 'missing extra: no error', "\n";
} catch (\OnnxRuntime\Text\TextException $x) {
    echo 'missing extra: ', explode(':', $x->getMessage())[0], "\n";
}
?>
--EXPECT--
array(0) {
}
array(0) {
}
suggestions: 1
missing extra: CONFIG_INVALID
