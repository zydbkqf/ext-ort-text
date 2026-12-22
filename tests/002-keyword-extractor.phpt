--TEST--
KeywordExtractor: single-document frequency ranking with default stopword filtering, topK truncation
--SKIPIF--
<?php if (!extension_loaded('ort_text')) die('skip ort_text not loaded'); ?>
--FILE--
<?php
use OnnxRuntime\Text\KeywordExtractor;

$kw = new KeywordExtractor();
$kw->load([]);
$out = $kw->extract("the cat sat on the mat the cat ran", ["topK" => 3]);
foreach ($out as $item) {
    echo $item['keyword'], ' freq=', $item['frequency'], "\n";
}
?>
--EXPECT--
cat freq=2
sat freq=1
mat freq=1
