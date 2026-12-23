--TEST--
KeywordExtractor: custom stopwords, disabling the default list, and corpus TF-IDF weighting
--SKIPIF--
<?php if (!extension_loaded('ort_text')) die('skip ort_text not loaded'); ?>
--FILE--
<?php
use OnnxRuntime\Text\KeywordExtractor;

// A) Caller-supplied stopword is filtered out; the default list still applies.
$custom = new KeywordExtractor();
$custom->load(["stopwords" => ["cat"]]);
$customOut = $custom->extract("the cat sat on the mat the cat ran", ["topK" => 10]);
$customKeys = array_column($customOut, 'keyword');
$catFiltered = !in_array('cat', $customKeys, true);

// B) Turning stopword filtering off keeps function words in the result.
$off = new KeywordExtractor();
$off->load(["filterStopwords" => false]);
$offOut = $off->extract("the cat sat on the mat", ["topK" => 10]);
$offKeys = array_column($offOut, 'keyword');
$theKept = in_array('the', $offKeys, true);

// C) Corpus TF-IDF: "cat" appears in all three documents (common, low idf);
// "mat" appears in one (rare, high idf).
$corpus = new KeywordExtractor();
$corpus->load(["documents" => [
    "cat sat mat",
    "cat dog park",
    "cat bird tree",
]]);
$corpusOut = $corpus->extract("cat mat", ["topK" => 10]);
$byKey = [];
foreach ($corpusOut as $row) {
    $byKey[$row['keyword']] = $row;
}
$matRare = $byKey['mat']['idf'] > $byKey['cat']['idf'];
$matFirst = array_key_first($byKey) === 'mat';
$finite = true;
foreach ($corpusOut as $row) {
    $finite = $finite && is_finite($row['tf']) && is_finite($row['idf']) && is_finite($row['score']);
}

// D) Batch entry scores the whole document set in one call; topK=0 yields an
// empty group per document.
$batch = new KeywordExtractor();
$batch->load([]);
$batchOut = $batch->extractMany([
    "cat sat mat",
    "cat dog park",
    "cat bird tree",
], ["topK" => 10]);
$batchGroups = count($batchOut);
$batchAllNonEmpty = true;
foreach ($batchOut as $group) {
    $batchAllNonEmpty = $batchAllNonEmpty && count($group) > 0;
}
$zero = $batch->extractMany(["cat sat mat", "cat dog park"], ["topK" => 0]);
$zeroAllEmpty = true;
foreach ($zero as $group) {
    $zeroAllEmpty = $zeroAllEmpty && count($group) === 0;
}

echo 'catFiltered=', $catFiltered ? 'yes' : 'no', "\n";
echo 'theKept=', $theKept ? 'yes' : 'no', "\n";
echo 'matRare=', $matRare ? 'yes' : 'no', "\n";
echo 'matFirst=', $matFirst ? 'yes' : 'no', "\n";
echo 'finite=', $finite ? 'yes' : 'no', "\n";
echo 'batchGroups=', $batchGroups, "\n";
echo 'batchAllNonEmpty=', $batchAllNonEmpty ? 'yes' : 'no', "\n";
echo 'zeroAllEmpty=', $zeroAllEmpty ? 'yes' : 'no', "\n";
?>
--EXPECT--
catFiltered=yes
theKept=yes
matRare=yes
matFirst=yes
finite=yes
batchGroups=3
batchAllNonEmpty=yes
zeroAllEmpty=yes
