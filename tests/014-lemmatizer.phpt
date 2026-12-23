--TEST--
Lemmatizer: dictionary -> suffix rule -> identity chain and index info
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!file_exists(__DIR__ . '/fixtures/lemma_dict.txt')) die('skip fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Text\Lemmatizer;

$l = new Lemmatizer();
$l->load(['language' => 'en', 'dictionary' => __DIR__ . '/fixtures/lemma_dict.txt',
          'expectedDigest' => hash_file('sha256', __DIR__ . '/fixtures/lemma_dict.txt')]);
echo 'loaded=', $l->isLoaded() ? '1' : '0', "\n";

foreach ($l->lemmatize('The studies went running bigger') as $t) {
    echo $t['text'], '|', $t['lemma'], '|', $t['source'], '|', $t['start'], '-', $t['end'], "\n";
}

$info = $l->indexInfo();
echo 'normalizationOrder=', $info['normalizationOrder'], "\n";
echo 'unicodeVersion=', $info['unicodeVersion'], "\n";
echo 'mappingDigest=', $info['lowercaseMappingDigest'], "\n";
echo 'dictDigestLen=', strlen($info['dictionaryDigest']), "\n";
echo 'revisionLen=', strlen($info['indexRevision']), "\n";
echo 'headwordList=', $info['headwordList'] ? '1' : '0', "\n";

$l->unload();
echo 'unloaded=', $l->isLoaded() ? '1' : '0', "\n";
var_export($l->indexInfo());
?>
--EXPECT--
loaded=1
The|The|identity|0-3
studies|study|dict|4-11
went|go|dict|12-16
running|run|rule|17-24
bigger|big|dict|25-31
normalizationOrder=nfc-then-lower
unicodeVersion=18.0.0
mappingDigest=69d07ee5e2b6f7ad1df6960094564cd7d0d5b678064546af292cff214dd2a893
dictDigestLen=64
revisionLen=16
headwordList=1
unloaded=0
NULL
