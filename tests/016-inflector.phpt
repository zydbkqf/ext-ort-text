--TEST--
Inflector: table irregular readings, rule regeneration, generate and paradigm round-trip
--SKIPIF--
<?php
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!file_exists(__DIR__ . '/fixtures/paradigm.bin')) die('skip fixture missing');
?>
--FILE--
<?php
use OnnxRuntime\Text\Inflector;

$i = new Inflector();
$i->load(['language' => 'en', 'paradigm' => __DIR__ . '/fixtures/paradigm.bin']);
echo 'loaded=', $i->isLoaded() ? '1' : '0', "\n";

foreach ($i->analyze('went mice better walked') as $t) {
    echo $t['text'], ' [', $t['start'], '-', $t['end'], "]\n";
    foreach ($t['analyses'] as $a) {
        echo '  ', $a['lemma'], '/', $a['upos'], '/', $a['source'], '/',
             json_encode($a['features']), "\n";
    }
}

echo 'generate go Inf => ', json_encode($i->generate('go', ['VerbForm' => 'Inf'])), "\n";
echo 'generate mouse Plur => ', json_encode($i->generate('mouse', ['Number' => 'Plur'])), "\n";
echo 'generate walk Plur => ', json_encode($i->generate('walk', ['Number' => 'Plur'])), "\n";
echo 'generate good Cmp => ', json_encode($i->generate('good', ['Degree' => 'Cmp'])), "\n";

foreach ($i->paradigm('go') as $e) {
    if ($e['pos'] !== 'VERB') continue;
    echo $e['pos'], '/', $e['basis'], "\n";
    foreach ($e['forms'] as $f) {
        echo '  ', $f['form'], '/', $f['source'], '/', json_encode($f['features']), "\n";
    }
}
echo 'paradigm better => ', json_encode($i->paradigm('better')), "\n";

$info = $i->indexInfo();
echo 'normalizationOrder=', $info['normalizationOrder'], "\n";
echo 'unicodeVersion=', $info['unicodeVersion'], "\n";
echo 'mappingDigest=', $info['lowercaseMappingDigest'], "\n";
echo 'dictDigestLen=', strlen($info['dictionaryDigest']), "\n";
echo 'revisionLen=', strlen($info['indexRevision']), "\n";
echo 'headwordList=', $info['headwordList'] ? '1' : '0', "\n";

$i->unload();
echo 'unloaded=', $i->isLoaded() ? '1' : '0', "\n";
var_export($i->indexInfo());
?>
--EXPECT--
loaded=1
went [0-4]
  go/VERB/dict/{"Tense":"Past","VerbForm":"Fin"}
mice [5-9]
  mouse/NOUN/dict/{"Number":"Plur"}
better [10-16]
  good/ADJ/dict/{"Degree":"Cmp"}
walked [17-23]
  walk/VERB/rule/{"Tense":"Past","VerbForm":"Fin"}
  walk/VERB/rule/{"Tense":"Past","VerbForm":"Part"}
generate go Inf => ["go"]
generate mouse Plur => ["mice"]
generate walk Plur => ["walks"]
generate good Cmp => ["better"]
VERB/dict
  go/dict/{"VerbForm":"Inf"}
  went/dict/{"Tense":"Past","VerbForm":"Fin"}
  gone/dict/{"Tense":"Past","VerbForm":"Part"}
  going/dict/{"VerbForm":"Ger"}
  goes/dict/{"Number":"Sing","Person":"3","Tense":"Pres","VerbForm":"Fin"}
paradigm better => []
normalizationOrder=nfc-then-lower
unicodeVersion=15.1.0
mappingDigest=fe1114e9f5bdbed13dd3a3ebd16f22e2705cd6c5be35ca19b585b33af12fa650
dictDigestLen=64
revisionLen=16
headwordList=0
unloaded=0
NULL
