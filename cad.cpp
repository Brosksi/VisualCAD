#include <igl/readOFF.h>
#include <igl/per_face_normals.h>
#include <igl/decimate.h>
#include <Eigen/Geometry>
#include <iostream>
#include <sstream>    // new: for std::istringstream in command loop
#include <string>     // new: for std::string in command loop
#include <algorithm>
#include <numeric>

Eigen :: MatrixXd V; 
Eigen :: MatrixXi F; 

int main(int argv, char * argc[]){
    std :: string path = "/Users/divayagarwal/libigl/build/_deps/libigl_tutorial_data-src/bunny.off";
    igl ::readOFF(path, V, F);

    Eigen ::MatrixXd V_dec;
    Eigen ::MatrixXi F_dec;

    Eigen :: VectorXi J, I;
    igl :: decimate(V, F, 2000, true, V_dec, F_dec, J, I);
    V = V_dec;
    F = F_dec;
    // Compute bounding box, then center it at origin
    double min_x = V.col(0).minCoeff(), max_x = V.col(0).maxCoeff();
    double min_y = V.col(1).minCoeff(), max_y = V.col(1).maxCoeff();
    double min_z = V.col(2).minCoeff(), max_z = V.col(2).maxCoeff();
    Eigen :: RowVector3d center((min_x+max_x)/2, (min_y+max_y)/2, (min_z+max_z)/2);
    V = V.rowwise() - center;

    // Recompute bounding box (now symmetric around origin)
    min_x = V.col(0).minCoeff(); max_x = V.col(0).maxCoeff();
    min_y = V.col(1).minCoeff(); max_y = V.col(1).maxCoeff();
    min_z = V.col(2).minCoeff(); max_z = V.col(2).maxCoeff();
    double mesh_width  = max_x - min_x;
    double mesh_height = max_y - min_y;
    double mesh_depth  = max_z - min_z;
    double mesh_size   = std::max({mesh_width, mesh_height, mesh_depth});

    double img_w = 1280.0, img_h = 720.0;
    double cx = img_w / 2.0;
    double cy = img_h / 2.0;
    double dist = std::max(mesh_size * 2.5, -min_z + 0.01);

    double f_w = img_w * 0.9 * dist / mesh_width;
    double f_h = img_h * 0.9 * dist / mesh_height;
    double f = std::min(f_w, f_h);

    V *= 0.5;

    Eigen :: MatrixXd N;
    igl ::per_face_normals(V, F, N);
    Eigen :: Vector3d light_dir(0.577, 0.577, 0.577);
    light_dir.normalize();
    double ambient = 0.3;

    
    // 2d projection here

    Eigen :: MatrixXd screen(V.rows(), 2);
    for (int i = 0; i < V.rows(); i++){
        double z = V(i,2) + dist;
        screen(i,0) = (f * V(i,0) / z) + cx;
        screen(i,1) = cy - (f * V(i,1) / z);
    }



    // painters theorum or whatever, we calculate depth at each point i which is a triangle
    // we then average that to then put into face_depth
    Eigen :: VectorXd face_depth(F.rows());
    for (int i = 0; i < F.rows(); i++) {
        double z0 = V(F(i,0), 2) + dist;
        double z1 = V(F(i,1), 2) + dist;
        double z2 = V(F(i,2), 2) + dist;
        face_depth(i) = (z0 + z1 + z2) / 3.0;
    }

    //using facedepth here to order the vertices. the one with the shorter depth goes first. 
    std :: vector<int> face_order(F.rows());
    std :: iota(face_order.begin(), face_order.end(), 0);
    std :: sort(face_order.begin(), face_order.end(),
        [&](int a, int b) { return face_depth(a) < face_depth(b);});

    std :: cout << V.rows() << " " << F.rows() << " " << cx << " " << cy << " " << f << " " << dist << "\n";  // new: added camera params (cx cy f dist) for Python back_project
    for (int i = 0; i < V.rows(); i++){
        std :: cout << screen(i,0) << " " << screen(i,1) << " " << V(i,0) << " " << V(i,1) << " " << V(i,2) << "\n";  // new: added V 3D coords for Python rotation math
    }
    for (int idx : face_order){
        double brightness = std::max(ambient, N.row(idx).dot(light_dir));
        std :: cout << F(idx,0) << " " << F(idx,1) << " " << F(idx,2) << " " << brightness << "\n";
    }

    std :: cout.flush();


    std::string cmd_line;                                      // new
    while (std::getline(std::cin, cmd_line)) {                 // new: waits for Python to send a transformation command
        std::istringstream iss(cmd_line);                      // new
        double rot_cx, rot_cy, rot_cz;                         // new: rotation center (mesh-space)
        double m00, m01, m02, m10, m11, m12, m20, m21, m22;    // new: 3x3 rotation matrix
        double dx, dy;                                          // new: pixel-space translation
        if (!(iss >> rot_cx >> rot_cy >> rot_cz                // new
                  >> m00 >> m01 >> m02 >> m10 >> m11 >> m12 >> m20 >> m21 >> m22
                  >> dx >> dy)) {
            break;  
        }

        Eigen::RowVector3d rot_center(rot_cx, rot_cy, rot_cz);  // new
        Eigen::Matrix3d R_mat;                                   // new
        R_mat << m00, m01, m02, m10, m11, m12, m20, m21, m22;   // new

        double z_depth = rot_cz + dist;                          // new: convert pixel tx/ty to mesh-space
        double tx = dx * z_depth / f;                            // new
        double ty = dy * z_depth / f;                            // new
        Eigen::RowVector3d t_vec(tx, ty, 0);                     // new

        // new: translate to origin, rotate, translate back, then translate
        V = (V - rot_center.replicate(V.rows(), 1)) * R_mat.transpose() + rot_center.replicate(V.rows(), 1) + t_vec.replicate(V.rows(), 1);  // new: replicate to avoid rowwise crash

        igl::per_face_normals(V, F, N);                          // new: recompute normals for correct lighting after rotation

        for (int i = 0; i < V.rows(); i++) {                     // new: re-project
            double z = V(i,2) + dist;
            screen(i,0) = f * V(i,0) / z + cx;
            screen(i,1) = cy - f * V(i,1) / z;
        }

        for (int i = 0; i < F.rows(); i++) {                     // new: recompute face depths for painter's sort
            double z0 = V(F(i,0),2) + dist;
            double z1 = V(F(i,1),2) + dist;
            double z2 = V(F(i,2),2) + dist;
            face_depth(i) = (z0 + z1 + z2) / 3.0;
        }

        std::iota(face_order.begin(), face_order.end(), 0);      // new: re-sort faces back-to-front
        std::sort(face_order.begin(), face_order.end(),
            [&](int a, int b) { return face_depth(a) < face_depth(b); });

        std::cout << V.rows() << " " << F.rows() << " " << cx << " " << cy << " " << f << " " << dist << "\n";  // new: output fresh mesh data
        for (int i = 0; i < V.rows(); i++) {                     // new
            std::cout << screen(i,0) << " " << screen(i,1) << " " << V(i,0) << " " << V(i,1) << " " << V(i,2) << "\n";  // new
        }
        for (int idx : face_order) {                             // new
            double brightness = std::max(ambient, N.row(idx).dot(light_dir));  // new
            std::cout << F(idx,0) << " " << F(idx,1) << " " << F(idx,2) << " " << brightness << "\n";  
        }
        std::cout.flush();                                       
    }
}
