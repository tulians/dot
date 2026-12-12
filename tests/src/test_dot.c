#include "matrix.h"
#include "nn.h"
#include "tests.h"
#include "unity.h"

#define EPS 1e-5f

void setUp(void) {}
void tearDown(void) {}

static void assert_floats(const float* expected, const float* actual, int count) {
    for (int i = 0; i < count; i++) {
        TEST_ASSERT_FLOAT_WITHIN(EPS, expected[i], actual[i]);
    }
}

void test_matrix_multiply_identity(void) {
    float a_data[4] = {1, 2, 3, 4};
    float i_data[4] = {1, 0, 0, 1};
    float c_data[4] = {0};
    Matrix a = {2, 2, a_data};
    Matrix identity = {2, 2, i_data};
    Matrix c = {2, 2, c_data};

    matrix_multiply(&a, &identity, &c);
    assert_floats(a_data, c_data, 4);
}

void test_matrix_multiply_general(void) {
    float a_data[4] = {1, 2, 3, 4};
    float b_data[4] = {5, 6, 7, 8};
    float c_data[4] = {0};
    float expected[4] = {19, 22, 43, 50};
    Matrix a = {2, 2, a_data};
    Matrix b = {2, 2, b_data};
    Matrix c = {2, 2, c_data};

    matrix_multiply(&a, &b, &c);
    assert_floats(expected, c_data, 4);
}

void test_matrix_multiply_q15(void) {
    int16_t a_data[4] = {16384, 0, 0, 16384};
    int16_t b_data[4] = {16384, 16384, 16384, 16384};
    int16_t c_data[4] = {0};
    MatrixQ15 a = {2, 2, a_data};
    MatrixQ15 b = {2, 2, b_data};
    MatrixQ15 c = {2, 2, c_data};

    matrix_multiply_q15(&a, &b, &c);
    for (int i = 0; i < 4; i++) {
        TEST_ASSERT_EQUAL_INT16(8192, c_data[i]);
    }
}

void test_activation_relu(void) {
    float data[4] = {-1.0f, 0.0f, 2.0f, -0.5f};
    float expected[4] = {0.0f, 0.0f, 2.0f, 0.0f};
    Matrix m = {1, 4, data};

    activation_relu(&m);
    assert_floats(expected, data, 4);
}

void test_activation_relu_q15(void) {
    int16_t data[4] = {-100, 0, 200, -1};
    int16_t expected[4] = {0, 0, 200, 0};
    MatrixQ15 m = {1, 4, data};

    activation_relu_q15(&m);
    for (int i = 0; i < 4; i++) {
        TEST_ASSERT_EQUAL_INT16(expected[i], data[i]);
    }
}

void test_dense_layer_forward_relu(void) {
    float in_data[2] = {1, 2};
    float w_data[4] = {1, -1, 1, -1};
    float b_data[2] = {0.5f, 0.5f};
    float out_data[2] = {0};
    float expected[2] = {3.5f, 0.0f};
    Matrix input = {1, 2, in_data};
    Matrix weights = {2, 2, w_data};
    Matrix biases = {1, 2, b_data};
    Matrix output = {1, 2, out_data};
    DenseLayer layer = {&weights, &biases, ACTIVATION_RELU};

    dense_layer_forward(&layer, &input, &output);
    assert_floats(expected, out_data, 2);
}

void test_dense_layer_forward_linear_no_bias(void) {
    float in_data[2] = {1, 2};
    float w_data[4] = {1, -1, 1, -1};
    float out_data[2] = {0};
    float expected[2] = {3.0f, -3.0f};
    Matrix input = {1, 2, in_data};
    Matrix weights = {2, 2, w_data};
    Matrix output = {1, 2, out_data};
    DenseLayer layer = {&weights, NULL, ACTIVATION_LINEAR};

    dense_layer_forward(&layer, &input, &output);
    assert_floats(expected, out_data, 2);
}

void test_sequential_forward_with_workspace(void) {
    float w_data[4] = {2, 0, 0, 2};
    float in_data[2] = {1, 2};
    float a_data[2] = {0};
    float b_data[2] = {0};
    float out_data[2] = {0};
    float expected[2] = {8, 16};
    Matrix weights = {2, 2, w_data};
    Matrix input = {1, 2, in_data};
    Matrix ws_a = {1, 2, a_data};
    Matrix ws_b = {1, 2, b_data};
    Matrix output = {1, 2, out_data};
    DenseLayer layers[3] = {{&weights, NULL, ACTIVATION_LINEAR},
                            {&weights, NULL, ACTIVATION_LINEAR},
                            {&weights, NULL, ACTIVATION_LINEAR}};
    SequentialModel model = {layers, 3};

    sequential_forward_with_workspace(&model, &input, &ws_a, &ws_b, &output);
    assert_floats(expected, out_data, 2);
}

void test_sequential_forward(void) {
    float w_data[4] = {2, 0, 0, 2};
    float in_data[2] = {1, 2};
    float d0[2] = {0};
    float d1[2] = {0};
    float d2[2] = {0};
    float expected[2] = {8, 16};
    Matrix weights = {2, 2, w_data};
    Matrix input = {1, 2, in_data};
    Matrix buffers[3] = {{1, 2, d0}, {1, 2, d1}, {1, 2, d2}};
    DenseLayer layers[3] = {{&weights, NULL, ACTIVATION_LINEAR},
                            {&weights, NULL, ACTIVATION_LINEAR},
                            {&weights, NULL, ACTIVATION_LINEAR}};
    SequentialModel model = {layers, 3};

    sequential_forward(&model, &input, buffers);
    assert_floats(expected, d2, 2);
}

void test_run_unit_tests(void) {
    TEST_ASSERT_TRUE(run_unit_tests());
}

int main(void) {
    UNITY_BEGIN();
    RUN_TEST(test_matrix_multiply_identity);
    RUN_TEST(test_matrix_multiply_general);
    RUN_TEST(test_matrix_multiply_q15);
    RUN_TEST(test_activation_relu);
    RUN_TEST(test_activation_relu_q15);
    RUN_TEST(test_dense_layer_forward_relu);
    RUN_TEST(test_dense_layer_forward_linear_no_bias);
    RUN_TEST(test_sequential_forward_with_workspace);
    RUN_TEST(test_sequential_forward);
    RUN_TEST(test_run_unit_tests);
    return UNITY_END();
}
