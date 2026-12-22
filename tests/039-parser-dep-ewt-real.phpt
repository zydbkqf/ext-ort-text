--TEST--
Dependency parser (UD EWT biaffine) real fixture: assets and rel/pos vocabulary integrity only. The PHP DependencyParser engine is not ported yet (#351); decode assertions land with it. SKIP if the weights are absent.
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

$assets = rm_verify('parser_dep_ewt');
foreach (['model', 'config', 'tokenizer', 'labels'] as $role) {
    if (!isset($assets[$role])) {
        echo "missing role=$role\n";
        exit(1);
    }
}

$vocabs = json_decode(file_get_contents($assets['labels']), true);
$dense = static function (array $table): bool {
    $ids = array_values($table);
    sort($ids);
    return $ids === range(0, count($ids) - 1);
};
$relOk = isset($vocabs['rel_vocab']) && is_array($vocabs['rel_vocab']) && $dense($vocabs['rel_vocab']);
$posOk = isset($vocabs['pos_vocab']) && is_array($vocabs['pos_vocab']) && $dense($vocabs['pos_vocab']);

echo 'roles=', implode(',', array_keys($assets)), "\n";
echo 'relVocab=', $relOk ? 'yes' : 'no', ' n=', count($vocabs['rel_vocab'] ?? []), "\n";
echo 'posVocab=', $posOk ? 'yes' : 'no', ' n=', count($vocabs['pos_vocab'] ?? []), "\n";
?>
--EXPECT--
roles=model,config,tokenizer,labels
relVocab=yes n=53
posVocab=yes n=19
