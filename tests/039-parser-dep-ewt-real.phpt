--TEST--
Dependency parser (UD EWT biaffine) real fixture: rel/pos vocabulary integrity, the ROOT-slot token mapping and an end-to-end parse. The engine fills the ROOT slot with token id 1 ([CLS]) and pads with id 0 ([PAD]). SKIP if the weights are absent.
--SKIPIF--
<?php
require __DIR__ . '/fixtures/real_fixture_helper.php';
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!rm_assets_present('parser_dep_ewt')) die('skip Parser model fixture missing');
?>
--FILE--
<?php
require __DIR__ . '/fixtures/real_fixture_helper.php';
use OnnxRuntime\Session;
use OnnxRuntime\Text\Tokenizer;
use OnnxRuntime\Text\DependencyParser;

$assets = rm_verify('parser_dep_ewt');
foreach (['model', 'config', 'tokenizer', 'labels'] as $role) {
    if (!isset($assets[$role])) {
        echo "missing role=$role\n";
        exit(1);
    }
}

$vocabs = json_decode(file_get_contents($assets['labels']), true);
$dense = static function (array $table): bool {
    $ids = [];
    foreach ($table as $id) {
        if (!is_int($id) || $id < 0) return false;
        $ids[] = $id;
    }
    sort($ids);
    return $ids === range(0, count($ids) - 1);
};
$relOk = isset($vocabs['rel_vocab']) && is_array($vocabs['rel_vocab']) && $dense($vocabs['rel_vocab']);
$posOk = isset($vocabs['pos_vocab']) && is_array($vocabs['pos_vocab']) && $dense($vocabs['pos_vocab']);

// The engine fills the ROOT slot (row 0) with constant token id 1 and pads the
// rest of the 20-slot row with id 0. In this checkpoint id 1 is the [CLS] token
// and id 0 is [PAD]; pin that mapping so a swapped model/tokenizer cannot drift
// the root-slot convention the decoder relies on.
$tokenizer = json_decode(file_get_contents($assets['tokenizer']), true);
$added = $tokenizer['added_tokens'] ?? [];
$idToContent = [];
$contentToId = [];
foreach ($added as $token) {
    $idToContent[$token['id']] = $token['content'];
    $contentToId[$token['content']] = $token['id'];
}
// Scoped to this fixed checkpoint: its tokenizer stores specials in
// added_tokens. A different tokenizer type may represent specials differently,
// so this is not a generic validator rule.
$rootOk = ($idToContent[1] ?? null) === '[CLS]'
    && ($contentToId['[CLS]'] ?? -1) === 1
    && ($idToContent[0] ?? null) === '[PAD]'
    && ($contentToId['[PAD]'] ?? -1) === 0;

// Flip label=>id into an id=>label table. Order by numeric id explicitly: the
// JSON object is not guaranteed to list labels in id order, so the id=>label
// mapping must not depend on insertion order.
$deprelById = array_flip($vocabs['rel_vocab']);
ksort($deprelById, SORT_NUMERIC);
$deprel = array_values($deprelById);
$uposById = array_flip($vocabs['pos_vocab']);
ksort($uposById, SORT_NUMERIC);
$upos = array_values($uposById);
$deprelSet = array_flip($deprel);
$uposSet = array_flip($upos);

$tok = new Tokenizer();
$tok->load(['tokenizer' => $assets['tokenizer']]);

$parser = new DependencyParser();
$parser->load([
    'model' => $assets['model'],
    'session' => new Session($assets['model']),
    'tokenizer' => $tok,
    'inputs' => ['inputIds' => 'subwords'],
    'outputs' => ['arc' => 's_arc', 'rel' => 's_rel', 'pos' => 's_pos'],
    'labels' => ['deprel' => $deprel, 'upos' => $upos],
    'maxTokens' => 128,
    'maxBatchSize' => 1,
]);

$text = 'The cat sat on the mat.';
$textLen = rm_utf16_length($text);
$run = fn() => $parser->parse([$text]);
$trees = $run()[0];
$repeat = $run()[0];

$known = true;
$inRange = true;
$headsValid = true;
$roots = 0;
$tokenCount = 0;
foreach ($trees as $sentence) {
    $n = count($sentence);
    foreach ($sentence as $t) {
        ++$tokenCount;
        if (!isset($deprelSet[$t['deprel']]) || !isset($uposSet[$t['upos']])) $known = false;
        if ($t['start'] < 0 || $t['end'] > $textLen || $t['start'] >= $t['end']) $inRange = false;
        if ($t['head'] < 0 || $t['head'] > $n) $headsValid = false;
        if ($t['head'] === 0) ++$roots;
    }
}
$repeatOk = count($repeat) === count($trees);
if ($repeatOk) {
    foreach ($trees as $i => $sentence) {
        foreach ($sentence as $j => $t) {
            if ($repeat[$i][$j]['text'] !== $t['text'] || $repeat[$i][$j]['head'] !== $t['head'] ||
                $repeat[$i][$j]['deprel'] !== $t['deprel'] || $repeat[$i][$j]['upos'] !== $t['upos']) {
                $repeatOk = false;
            }
        }
    }
}

echo 'roles=', implode(',', array_keys($assets)), "\n";
echo 'relVocab=', $relOk ? 'yes' : 'no', ' n=', count($vocabs['rel_vocab'] ?? []), "\n";
echo 'posVocab=', $posOk ? 'yes' : 'no', ' n=', count($vocabs['pos_vocab'] ?? []), "\n";
echo 'rootSlot=', $rootOk ? 'yes' : 'no', ' cls=', $contentToId['[CLS]'] ?? -1, ' pad=', $contentToId['[PAD]'] ?? -1, "\n";
echo 'tokens=', $tokenCount, ' roots=', $roots, "\n";
echo 'known=', $known ? 'yes' : 'no', "\n";
echo 'inRange=', $inRange ? 'yes' : 'no', "\n";
echo 'headsValid=', $headsValid ? 'yes' : 'no', "\n";
echo 'repeatOk=', $repeatOk ? 'yes' : 'no', "\n";
?>
--EXPECT--
roles=model,config,tokenizer,labels
relVocab=yes n=53
posVocab=yes n=19
rootSlot=yes cls=1 pad=0
tokens=6 roots=1
known=yes
inRange=yes
headsValid=yes
repeatOk=yes
