from sklearn.linear_model import LinearRegression
from tqdm import tqdm
import numpy as np
import cv2


def find_intersection(line_1, line_2):
    """ Find the intersection point of two lines defined by their endpoints.
    :param line_1:
    :param line_2:
    :return: x, y coordinates of the intersection point, or None if lines are parallel
    """
    x1, y1 = line_1[0]
    x2, y2 = line_1[1]
    x3, y3 = line_2[0]
    x4, y4 = line_2[1]
    if x1 == x2:
        m1 = None
    else:
        m1 = (y2 - y1) / (x2 - x1)

    if x3 == x4:
        m2 = None
    else:
        m2 = (y4 - y3) / (x4 - x3)

    if m1 == m2:
        return None  # Lines are parallel, no intersection

    if m1 is not None and m2 is not None:
        x = (m1 * x1 - y1 - m2 * x3 + y3) / (m1 - m2)
        y = m1 * (x - x1) + y1
    elif m1 is None:
        x = x1
        y = m2 * (x - x3) + y3
    else:  # m2 is None
        x = x3
        y = m1 * (x - x1) + y1

    return float(x.item()), float(y.item())


def find_angle_between_lines(line_1, line_2):
    """ Estimate angle between two lines defined by their endpoints.
    :param line_1:
    :param line_2:
    :return: angle in degrees
    """
    p1, p2 = line_1
    p3, p4 = line_2

    vector1 = (p2[0] - p1[0], p2[1] - p1[1])
    vector2 = (p4[0] - p3[0], p4[1] - p3[1])

    dot_product = vector1[0] * vector2[0] + vector1[1] * vector2[1]

    magnitude1 = np.sqrt(vector1[0] ** 2 + vector1[1] ** 2)
    magnitude2 = np.sqrt(vector2[0] ** 2 + vector2[1] ** 2)

    angle_radians = np.acos(dot_product / (magnitude1 * magnitude2))

    return np.degrees(angle_radians)


def grade_lines(line_1, line_2, target_position=(320, 380), expected_angle=90):
    """ Grade the quality of two detected lines as a pair, based on their angle and the edge points in the image.
    Not fully implemented - TODO

    :param line_1:
    :param line_2:
    :param target_position: expected position of the intersection point of the lines, in pixel coordinates
    :param expected_angle: expected angle between the lines, in degrees
    :return: floating point error score, lower is better
    """

    # Check the angle between two lines
    ang_diff = abs(find_angle_between_lines(line_1, line_2))
    # The angle should be close to 90 degrees or "expected_angle" degrees
    output_value = abs(ang_diff - expected_angle) * 2

    # Check the intersection point of the lines, it should be found, and close to the target position
    pt_intersection = find_intersection(line_1, line_2)
    if pt_intersection is None:
        return output_value + 500

    output_value = output_value + np.sqrt((pt_intersection[0] - target_position[0]) ** 2 +
                                          (pt_intersection[1] - target_position[1]) ** 2) * 0.5

    return output_value


def line_fitting(x_data, y_data):
    """ Fit a line to the given x and y data points using linear regression, and return the endpoints of the line and the R^2 score.
    :param x_data: x coordinates of the data points to fit the line to (in pixel coordinates)
    :param y_data: y coordinates of the data points to fit the line to (in pixel coordinates)
    :return: (pt1, pt2) - endpoints of the fitted line, r_squared - R^2 score of the fit
    """
    if len(x_data) < 5 or len(y_data) < 5:
        return None, None
    x_data = np.array(x_data).reshape((-1, 1))
    y_data = np.array(y_data)

    # Fit a linear regression model (degree 1) to the data
    model = LinearRegression().fit(x_data, y_data)

    r_squared = model.score(x_data, y_data)
    pt1 = (x_data[0], model.predict(np.array(x_data[0]).reshape((-1, 1))))
    pt2 = (x_data[-1], model.predict(np.array(x_data[-1]).reshape((-1, 1))))

    return (pt1, pt2), r_squared  # 2 point line, weight


def find_optimal_lines(edge_matrix):
    """ Find the optimal pair of lines that best fit the edge points in the given edge matrix, by splitting the image
    into two parts at different x coordinates and fitting a line to each part, and selecting the pair of lines with
    the best combined R^2 score.

    :param edge_matrix: OpenCV edge matrix (binary image where edges are marked with non-zero values)
    :return: ((line_1, line_2), best_r2_score) - line_1 and line_2 are the endpoints of the two detected lines, best_score is the combined R^2 score of the fit
    """
    x_data = []
    y_data = []
    # go over all points:
    for x in range(edge_matrix.shape[1]):  # could be moved outside for faster execution
        for y in range(edge_matrix.shape[0]):
            if edge_matrix[y, x] == 0:
                continue
            x_data.append(x)
            y_data.append(y)

    idx = 0  # index to split x_data and y_data into 2 parts for line fitting
    lines_with_weights = []
    # for every x point split images into 2 sides, sum weights
    for x in tqdm(range(60, edge_matrix.shape[1]-60)):
        while idx < len(x_data) and x_data[idx] < x:
            idx += 1
        line_1, weight_1 = line_fitting(x_data[:idx], y_data[:idx])
        line_2, weight_2 = line_fitting(x_data[idx:], y_data[idx:])
        if line_1 is None or line_2 is None:
            continue
        lines_with_weights.append((weight_1 * weight_2,
                                   line_1,
                                   ((line_2[0][0], line_2[0][1]), (line_2[1][0], line_2[1][1]))))

    if len(lines_with_weights) == 0:
        print("Error: No lines found.")
        return None, None

    # Sort by combined weight (R^2 score) and return the best pair of lines
    lines_with_weights.sort(key=lambda xx: xx[0])
    return (lines_with_weights[-1][1], lines_with_weights[-1][2]), lines_with_weights[-1][0]


def prefilter_image(input_image):
    """ Apply a series of filters to the image to reduce noise and enhance edges before line detection.
    :param input_image: OpenCV image matrix (grayscale/BGR format)
    :return: Filtered image matrix
    """
    filtered_image = cv2.medianBlur(input_image, 5)
    filtered_image = cv2.GaussianBlur(filtered_image, (5, 5), 0)
    filtered_image = cv2.medianBlur(filtered_image, 7)
    return filtered_image


def process_image(source_image, output_path_prefix = None):
    """ Process the input image to detect lines and estimate the cone tip position, and optionally save intermediate results to files.

    :param source_image: OpenCV image matrix (grayscale/BGR format)
    :param output_path_prefix: path prefix for saving intermediate results (filtered image, edges, detections), if None - no images will be rendered or saved
    :return: est_cone_tip_point - estimated (x, y) coordinates of the cone tip in pixel coordinates, r2 - R^2 score of the line fitting, lines_grading - grading score of the detected lines
    """
    filtered_image = prefilter_image(source_image)

    # Edge detection
    edges = cv2.Canny(image=filtered_image, threshold1=100, threshold2=200)  # Canny Edge Detection

    # Perform line fitting and intersection point estimation
    lines, r2 = find_optimal_lines(edges)
    print(f'Fitting value: {r2}')
    est_cone_tip_point = find_intersection(lines[0], lines[1])
    print(f"Intersection point: {est_cone_tip_point}")

    # Draw the detected lines and intersection point on the original image, and save the results to files
    if output_path_prefix is not None:
        line_image = np.zeros_like(source_image)
        for line in lines:
            pt1 = (int(line[0][0].item()), int(line[0][1].item()))
            pt2 = (int(line[1][0].item()), int(line[1][1].item()))
            cv2.line(line_image, pt1, pt2, (0, 255, 0), 2, cv2.LINE_AA)

        cv2.circle(line_image, (int(est_cone_tip_point[0]), int(est_cone_tip_point[1])), 6, (200, 0, 0), 2)
        lines_edges = cv2.addWeighted(source_image, 0.6, line_image, 1, 0)

        cv2.imwrite(output_path_prefix+'_filtered.png', filtered_image)
        cv2.imwrite(output_path_prefix+'_edges.png', edges)
        cv2.imwrite(output_path_prefix+'_detections.png', lines_edges)

    # Optionally, grade the detected lines based on their angle and intersection point
    lines_grading = grade_lines(lines[0], lines[1], target_position=(320, 380), expected_angle=90)

    return est_cone_tip_point, r2, lines_grading


if __name__ == "__main__":
    """ Example usage of the image processing functions to detect lines and estimate cone tip position from an input image, and save intermediate results to files."""
    example_image_path = "./example_0.0x-1.0y.png"
    image = cv2.imread(example_image_path, cv2.IMREAD_COLOR)

    output_images = "example_"

    cone_tip, r2, lines_grade = process_image(image, output_images)
    print(f"Estimated cone tip position: {cone_tip}, R^2: {r2}, Lines grading: {lines_grade}")
    # Move the tip based on the estimated position, after checking r2 and optionally lines grading
