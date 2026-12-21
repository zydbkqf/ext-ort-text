--TEST--
ReadabilityAnalyzer: English rule counts and frozen readability formulas
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
?>
--FILE--
<?php
use OnnxRuntime\Text\ReadabilityAnalyzer;

$r = new ReadabilityAnalyzer();
$r->load(["language" => "en"]);
echo "loaded=", $r->isLoaded() ? "1" : "0", "\n";

$rep = $r->analyze("The quick brown fox jumps over the lazy dog.");
foreach ($rep['metrics'] as $name => $m) {
    $v = $m['value'] === null ? 'null' : round($m['value'], 3);
    echo $name, '=', $v, ' ', $m['unit'], "\n";
}
$r->unload();
echo "unloaded=", $r->isLoaded() ? "1" : "0", "\n";
?>
--EXPECT--
loaded=1
characterCount=44 characters
letterCount=35 letters
wordCount=9 words
sentenceCount=1 sentences
avgSentenceLength=9 words
avgWordLength=3.889 characters
syllableCount=11 syllables
fleschReadingEase=94.3 score
fleschKincaidGrade=2.342 grade
colemanLiauIndex=3.778 grade
automatedReadabilityIndex=6.097 grade
unloaded=0
