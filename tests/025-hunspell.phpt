--TEST--
Hunspell backend: load a dictionary, spell a correct word returns empty; misspelled word returns suggestions
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!defined('ORT_TEXT_WITH_HUNSPELL') || !ORT_TEXT_WITH_HUNSPELL) die('skip hunspell backend not compiled in');
$dic = getenv('ORTT_HUNSPELL_DIC');
$aff = getenv('ORTT_HUNSPELL_AFF');
if (!$dic || !$aff || !is_file($dic) || !is_file($aff)) die('skip hunspell dictionary not provided (ORTT_HUNSPELL_DIC/AFF)');
?>
--FILE--
<?php
use OnnxRuntime\Text\SpellChecker;
$sp = new SpellChecker();
$sp->load(['dic' => getenv('ORTT_HUNSPELL_DIC'), 'aff' => getenv('ORTT_HUNSPELL_AFF')]);

var_dump($sp->check('hello'));

$bad = $sp->check('helo');
$words = array_column($bad, 'word');
echo 'count: ', count($bad), "\n";
echo 'has hello: ', in_array('hello', $words) ? 'yes' : 'no', "\n";
?>
--EXPECT--
array(0) {
}
count: 5
has hello: yes
