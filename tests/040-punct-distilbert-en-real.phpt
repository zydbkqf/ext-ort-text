--TEST--
English DistilBERT punctuator real fixture: assets and label table integrity only. The PHP character-level Punctuator engine is not ported yet (#352); the WordPiece->character alignment and 5->4 label merge land with it. The merge is lossy: EXLAMATIONMARK and O -> none, so this checkpoint cannot restore exclamation marks. SKIP if the weights are absent.
--SKIPIF--
<?php
require __DIR__ . '/fixtures/real_fixture_helper.php';
if (!extension_loaded('ort_text')) die('skip ort_text not loaded');
if (!extension_loaded('onnxruntime')) die('skip onnxruntime core not loaded');
if (!rm_assets_present('punct_distilbert_en')) die('skip Punctuator model fixture missing');
?>
--FILE--
<?php
require __DIR__ . '/fixtures/real_fixture_helper.php';

$assets = rm_verify('punct_distilbert_en');
foreach (['model', 'config', 'tokenizer'] as $role) {
    if (!isset($assets[$role])) {
        echo "missing role=$role\n";
        exit(1);
    }
}

$config = json_decode(file_get_contents($assets['config']), true);
$id2label = $config['id2label'] ?? [];
$expected = ['QUESTIONMARK', 'EXLAMATIONMARK', 'COMMA', 'O', 'PERIOD'];
$labelsOk = array_values($id2label) === $expected;

echo 'roles=', implode(',', array_keys($assets)), "\n";
echo 'labels=', $labelsOk ? 'yes' : 'no', ' n=', count($id2label), "\n";
?>
--EXPECT--
roles=model,config,tokenizer
labels=yes n=5
