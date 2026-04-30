import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

public class Network {
    Neuron first = new Neuron();
    Neuron second = new Neuron();
    Neuron out = new Neuron();
    Neuron third = new Neuron();
    Neuron fourth = new Neuron();

    /*
     * Data flows:
     * inputs → hidden layer → output layer
     */
    public double predict(double x1, double x2) {

        // Pass inputs into hidden neurons
        double firstOut = first.predict(x1, x2);
        double secondOut = second.predict(x1, x2);
        double thirdOut = third.predict(firstOut, secondOut);
        double fourthOut = fourth.predict(firstOut, secondOut);

        // Hidden outputs become inputs to final neuron
        return out.predict(thirdOut, fourthOut);
    }

    /**
     * TRAINING FUNCTION
     * 
     * Uses gradient descent + backpropagation
     * to adjust weights and reduce error.
     */
    public void train(ArrayList<double[]> data, ArrayList<Double> answers) {

        double lr = 0.1; // learning rate

        // Repeat many times so the network can improve
        for (int epoch = 0; epoch < 10000; epoch++) {

            double totalLoss = 0;

            // Go through each training example
            for (int i = 0; i < data.size(); i++) {

                double x1 = data.get(i)[0];
                double x2 = data.get(i)[1]; 
                double correctAnswer = answers.get(i);   

                // =========================
                // 1. FORWARD PASS
                // =========================

                // Hidden neuron 1
                double z1 = first.rawValue(x1, x2);     
                double firstOut = first.predict(x1, x2); 

                // Hidden neuron 2
                double z2 =  second.rawValue(x1, x2); 
                double secondOut = second.predict(x1, x2);

                double z3 = third.rawValue(firstOut, secondOut);     
                double thirdOut = third.predict(firstOut, secondOut); 

                // Hidden neuron 2
                double z4 =  fourth.rawValue(firstOut, secondOut); 
                double fourthOut = fourth.predict(firstOut, secondOut);

                // Output neuron
                double z5 =  out.rawValue(thirdOut, fourthOut); 
                double pred = out.predict(thirdOut, fourthOut);

                // =========================
                // 2. LOSS (error)
                // =========================

                double error = pred - correctAnswer;

                // Mean Squared Error contribution
                totalLoss += error * error;

                // =========================
                // 3. BACKPROPAGATION
                // =========================
                // We compute how much each weight contributed to the error.

                // ----- Output neuron -----

                double predictionLoss = 2 * error;
                double predDerivitive = Neuron.sigmoidDerivative(z3);

                // Gradients for output neuron weights
                double grad_out_w1 = predictionLoss * predDerivitive * firstOut;
                double grad_out_w2 = predictionLoss * predDerivitive * secondOut;
                double grad_out_b  = predictionLoss * predDerivitive;

                // ----- Hidden neurons -----
                // Activation derivatives
                double dz1 = Neuron.sigmoidDerivative(z1);
                double dz2 = Neuron.sigmoidDerivative(z2);
                double dz3 = Neuron.sigmoidDerivative(z3);
                double dz4 = Neuron.sigmoidDerivative(z4);

                // Gradients for hidden neuron 1
                double grad_h1_w1 = predictionLoss * predDerivitive * out.w1 * dz1 * x1;
                double grad_h1_w2 = predictionLoss * predDerivitive * out.w1 * dz1 * x2;
                double grad_h1_b  = predictionLoss * predDerivitive * out.w1 * dz1;

                // Gradients for hidden neuron 2
                double grad_h2_w1 = predictionLoss * predDerivitive * out.w2 * dz2 * x1;
                double grad_h2_w2 = predictionLoss * predDerivitive * out.w2 * dz2 * x2;
                double grad_h2_b  = predictionLoss * predDerivitive * out.w2 * dz2;

                // Gradients for hidden neuron 3
                double grad_h3_w1 = predictionLoss * predDerivitive * out.w1 * dz3 * x1;
                double grad_h3_w2 = predictionLoss * predDerivitive * out.w1 * dz3 * x2;
                double grad_h3_b  = predictionLoss * predDerivitive * out.w1 * dz3;

                // Gradients for hidden neuron 4
                double grad_h4_w1 = predictionLoss * predDerivitive * out.w2 * dz4 * x1;
                double grad_h4_w2 = predictionLoss * predDerivitive * out.w2 * dz4 * x2;
                double grad_h4_b  = predictionLoss * predDerivitive * out.w2 * dz4;

                // =========================
                // 4. UPDATE WEIGHTS
                // =========================
                // Each neuron adjusts its own weights

                out.update(grad_out_w1, grad_out_w2, grad_out_b, lr);

                first.update(grad_h1_w1, grad_h1_w2, grad_h1_b, lr);
                second.update(grad_h2_w1, grad_h2_w2, grad_h2_b, lr);
                third.update(grad_h3_w1, grad_h3_w2, grad_h3_b, lr);
                fourth.update(grad_h4_w1, grad_h4_w2, grad_h4_b, lr);
            }

            // Print progress every 1000 epochs
            if (epoch % 1000 == 0) {
                System.out.println("Epoch " + epoch +
                        " Loss: " + (totalLoss / data.size()));
            }
        }
    }

    /**
     * Reads CSV file into a 2D list of strings
     */
    public static List<List<String>> readCSV(String filePath) {
        List<List<String>> data = new ArrayList<>();

        try (BufferedReader br = new BufferedReader(new FileReader(filePath))) {
            String line;
            while ((line = br.readLine()) != null) {
                data.add(Arrays.asList(line.split(",")));
            }
        } catch (IOException e) {
            e.printStackTrace();
        }

        return data;
    }


    public static void main(String [] args){
        ArrayList<double[]> data = new ArrayList<double[]>();
    	// data.add(new double[]{115/365, 66/150});
    	// data.add(new double[]{20/365, 32/150});
    	// data.add(new double[]{325/365, 29/150});
      	// data.add(new double[]{200/365,88/150});
    	ArrayList<Double> answers = new ArrayList<Double>();

        List<List<String>> raw = readCSV("/workspaces/AI2026/Pokédex.csv");
        for (int i = 1; i <raw.size(); i++) {
            // System.out.println(raw.get(0).get(18));
            // System.out.println(raw.get(0).get(12));
            // System.out.println(raw.get(0).get(16));
            double experienceGrowth = Double.parseDouble(raw.get(i).get(18));
            double captureRate = Double.parseDouble(raw.get(i).get(12));



            data.add(new double[]{experienceGrowth/1640000, captureRate/255});

    	    answers.add(Double.parseDouble(raw.get(i).get(16)));  
        }
    	Network network = new Network();
    	network.train(data, answers);

    	//Try making some predictions:
    	System.out.println("Wartortle should give 0 "+ network.predict(1059860, 45));
        System.out.println("Latias should give 1 "+ network.predict(1250000, 3));
    	// System.out.println("Should give yes "+network.predict(30/365, 25/150));
        
    }
}
