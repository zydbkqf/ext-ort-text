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
?>
--EXPECTF--
empty=0
capped=2
%d-%d
%d-%d
