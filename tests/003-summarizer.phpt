--TEST--
Summarizer: empty input degrades to an empty sentence list; maxSentences caps output
--SKIPIF--
<?php if (!extension_loaded('ort_text')) die('skip ort_text not loaded'); ?>
--FILE--
<?php
use OnnxRuntime\Text\Summarizer;

$sm = new Summarizer();
$sm->load([]);

$empty = $sm->summarize("");
echo 'empty=', count($empty['sentences']), "\n";

$text = "Alpha sentence here. Beta sentence over there. Gamma sentence as well.";
$top = $sm->summarize($text, ["maxSentences" => 2]);
echo 'capped=', count($top['sentences']), "\n";
foreach ($top['sentences'] as $s) {
    echo $s['start'], '-', $s['end'], "\n";
}

// Repeated sentences are kept, never de-duplicated.
$dup = $sm->summarize("The cat sits. The cat sits.", ["maxSentences" => 10]);
echo 'dup=', count($dup['sentences']), "\n";

// No shared term: every sentence stays a node; ties keep document position.
$iso = $sm->summarize("Alpha walks. Beta runs. Gamma jumps.", ["maxSentences" => 10]);
echo 'iso=', count($iso['sentences']), "\n";
$order = [];
foreach ($iso['sentences'] as $s) $order[] = $s['start'];
echo 'iso-order=', implode(',', $order), "\n";
?>
--EXPECTF--
empty=0
capped=2
%d-%d
%d-%d
dup=2
iso=3
iso-order=%d,%d,%d
