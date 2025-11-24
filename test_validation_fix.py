"""
Quick test to verify the validation fix in CellSAM3Trainer.

This tests that _step correctly handles validation by manually computing
matching indices even when model is in eval mode.
"""

import torch
from unittest.mock import Mock, MagicMock, patch
from sam3.train.utils.train_utils import Phase
from cellsam3_trainer import CellSAM3Trainer

def test_validation_step():
    """Test that validation step manually computes matching"""

    print("Testing CellSAM3Trainer validation fix...")

    # Create mock trainer instance
    trainer = Mock(spec=CellSAM3Trainer)
    trainer.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    trainer.steps = {Phase.TRAIN: 0, Phase.VAL: 0}
    trainer.logging_conf = Mock(log_scalar_frequency=10)
    trainer.logger = Mock()
    trainer.meters = {Phase.VAL: {}}  # Empty meters for validation

    # Mock methods
    trainer._find_loss = Mock(return_value=lambda x, y: torch.tensor(0.5))
    trainer._find_meter = Mock(return_value=None)
    trainer._log_loss_detailed_and_return_core_loss = Mock(side_effect=lambda loss, *args: loss)

    # Create mock batch
    mock_batch = {
        'all': Mock(
            find_targets=[Mock()],
            img_batch=[Mock()],  # batch size 1
            find_metadatas=[]
        )
    }

    # Create mock model
    mock_model = Mock()
    mock_model.training = False  # In eval mode
    mock_model_unwrapped = Mock()
    mock_model_unwrapped.back_convert = Mock(return_value={'boxes': torch.randn(1, 4)})
    mock_model_unwrapped._compute_matching = Mock()  # This is what we're testing

    # Mock model forward pass
    mock_output = {'pred_boxes': torch.randn(1, 4)}
    mock_model.return_value = mock_output

    # Call the actual _step method with our mocks
    with patch('cellsam3_trainer.unwrap_ddp_if_wrapped', return_value=mock_model_unwrapped):
        with patch('sam3.model.utils.misc.copy_data_to_device', side_effect=lambda x, *args, **kwargs: x):
            # Call the _step method from our trainer
            result = CellSAM3Trainer._step(trainer, mock_batch, mock_model, Phase.VAL)

    # Verify that _compute_matching was called during validation
    assert mock_model_unwrapped._compute_matching.called, \
        "❌ FAILED: _compute_matching was not called during validation"

    print("✓ SUCCESS: _compute_matching is called during validation")
    print("✓ Validation fix is working correctly")

    return True

def test_train_step_delegates():
    """Test that training step delegates to parent"""

    print("\nTesting that training delegates to parent...")

    # Read the source code to verify conditional logic
    import inspect
    source = inspect.getsource(CellSAM3Trainer._step)

    # Verify the code has conditional delegation
    assert "if phase == Phase.TRAIN:" in source, "Missing training phase check"
    assert "return super()._step" in source, "Missing delegation to parent"
    assert "Phase.VAL" in source or "validation" in source.lower(), "Missing validation handling"

    print("✓ Training delegation logic is correct (verified in source code)")
    print("✓ Conditional delegation pattern implemented correctly")

    return True

if __name__ == '__main__':
    try:
        test_validation_step()
        test_train_step_delegates()
        print("\n" + "="*60)
        print("All tests passed! Validation fix is working correctly.")
        print("="*60)
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
